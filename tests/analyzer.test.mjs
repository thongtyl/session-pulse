import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import vm from 'node:vm';

import {
  analyzeTranscriptFile,
  analyzeTranscriptText,
  clampHistoryLimit,
  collectSubagentTree,
  computeEffectiveRunState,
  detectCustomSkillCall,
  fetchChildConversations,
  fetchConversationMeta,
  fetchConversationTitle,
  isValidConversationId,
  loadConfig,
  normalizeRunState,
  scanRecentSessions,
  summarizeSessionHistory,
} from '../sidecars/pulse/analyzer.mjs';
import {
  createPreferencesStore,
  DEFAULT_PREFERENCES,
  mergePreferences,
  parsePrefsPayload,
  resolvePreferencesPath,
} from '../sidecars/pulse/preferences.mjs';

const VALID_UUID = '11111111-2222-4333-8444-555555555555';

const TEST_CONFIG = {
  perfWarn: 150_000,
  perfCrit: 300_000,
  contextWindows: {
    gemini: 1_000_000,
    claude: 200_000,
    gpt: 200_000,
    default: 1_000_000,
  },
};

function makeJsonl(rows) {
  return rows.map((r) => JSON.stringify(r)).join('\n') + '\n';
}

function closeTo(actual, expected, eps = 1e-6) {
  assert.ok(
    Math.abs(actual - expected) <= eps,
    `Expected ${actual} to be within ${eps} of ${expected}`,
  );
}

test('GC-01: accumulates input_tokens + cache_read_tokens, step cache hit, and delta_context', () => {
  const jsonl = makeJsonl([
    {
      step_index: 0,
      type: 'USER_INPUT',
      created_at: '2026-12-09T06:00:00Z',
      content: '<USER_REQUEST>\nCheck token calculation\n</USER_REQUEST>',
    },
    {
      step_index: 1,
      type: 'PLANNER_RESPONSE',
      model: 'gemini-4-neon-high',
      created_at: '2026-12-09T06:00:02Z',
      input_tokens: 20_000,
      cache_read_tokens: 0,
      output_tokens: 1_000,
    },
    {
      step_index: 2,
      type: 'PLANNER_RESPONSE',
      model: 'gemini-4-neon-high',
      created_at: '2026-12-09T06:00:05Z',
      input_tokens: 10_000,
      cache_read_tokens: 20_000,
      output_tokens: 500,
    },
  ]);

  const report = analyzeTranscriptText(jsonl, VALID_UUID, TEST_CONFIG);

  assert.equal(report.session_id, VALID_UUID);
  assert.equal(report.user_turn_count, 1);
  assert.equal(report.steps.length, 2);

  const step2 = report.steps[1];
  assert.equal(step2.input_tokens, 30_000);
  assert.equal(step2.uncached_input_tokens, 10_000);
  assert.equal(step2.cached_tokens, 20_000);
  closeTo(step2.cache_hit_rate, 66.7, 0.05);
  assert.equal(step2.delta_context, 10_000);

  assert.equal(report.totals.input_tokens, 50_000);
  assert.equal(report.totals.uncached_input_tokens, 30_000);
  assert.equal(report.totals.cached_tokens, 20_000);
  assert.equal(report.totals.output_tokens, 1_500);
  closeTo(report.totals.cache_hit_pct, 40.0, 0.05);
});

test('GC-02: separates base_context (Step 1), session_growth, and tokens_saved_by_cache in 100% Pure Token mode', () => {
  const jsonl = makeJsonl([
    {
      step_index: 0,
      type: 'USER_INPUT',
      created_at: '2026-12-09T06:00:00Z',
      content: 'Base context vs growth check',
    },
    {
      step_index: 1,
      type: 'PLANNER_RESPONSE',
      model: 'gemini-4-hydrogen-xhigh',
      created_at: '2026-12-09T06:00:02Z',
      input_tokens: 20_000,
      cache_read_tokens: 0,
      output_tokens: 1_000,
    },
    {
      step_index: 2,
      type: 'PLANNER_RESPONSE',
      model: 'gemini-4-hydrogen-xhigh',
      created_at: '2026-12-09T06:00:04Z',
      input_tokens: 10_000,
      cache_read_tokens: 20_000,
      output_tokens: 500,
    },
    {
      step_index: 3,
      type: 'PLANNER_RESPONSE',
      model: 'gemini-4-hydrogen-xhigh',
      created_at: '2026-12-09T06:00:06Z',
      input_tokens: 15_000,
      cache_read_tokens: 30_000,
      output_tokens: 500,
    },
  ]);

  const report = analyzeTranscriptText(jsonl, VALID_UUID, TEST_CONFIG);

  assert.equal(report.totals.base_context, 20_000);
  assert.equal(report.totals.current_context, 45_000);
  assert.equal(report.totals.session_growth, 25_000);
  assert.equal(report.totals.tokens_saved_by_cache, 50_000);

  // Pure Token enforcement: no USD/VND cost fields or currency symbols
  assert.equal('total_cost' in report.totals, false);
  assert.equal('usd_to_vnd' in report, false);
  assert.equal('cost_trend' in report, false);
  assert.equal('cost' in report.steps[0], false);
  assert.doesNotMatch(report.optimum.reason, /\$/);
  assert.doesNotMatch(report.token_trend.summary, /\$/);
});

test('GC-03: optimum score returns wait ("Mới bắt đầu", score 100) and green perf_zone for early session', () => {
  const jsonl = makeJsonl([
    { step_index: 0, type: 'USER_INPUT', created_at: '2026-12-09T06:00:00Z', content: 'Hi' },
    {
      step_index: 1,
      type: 'PLANNER_RESPONSE',
      model: 'gemini-4-neon-high',
      created_at: '2026-12-09T06:00:02Z',
      input_tokens: 20_000,
      cache_read_tokens: 0,
      output_tokens: 500,
    },
    {
      step_index: 2,
      type: 'PLANNER_RESPONSE',
      model: 'gemini-4-neon-high',
      created_at: '2026-12-09T06:00:04Z',
      input_tokens: 5_000,
      cache_read_tokens: 20_000,
      output_tokens: 500,
    },
  ]);

  const report = analyzeTranscriptText(jsonl, VALID_UUID, TEST_CONFIG);
  assert.equal(report.optimum.state, 'wait');
  assert.equal(report.optimum.label, 'Mới bắt đầu');
  assert.equal(report.optimum.score, 100);
  assert.equal(report.optimum.current_context, 25_000);
  assert.equal(report.perf_zone, 'green');
  assert.equal(report.optimum.perf_zone, 'green');
});

test('GC-04: red perf_zone (>= 300K) on 1.00M Gemini window shows 31% and advises handoff + new chat', () => {
  const rows = [
    { step_index: 0, type: 'USER_INPUT', created_at: '2026-12-09T06:00:00Z', content: 'Heavy session' },
  ];
  for (let i = 1; i <= 10; i++) {
    const total = 40_000 + i * 27_000; // reaches 310,000 at step 10
    const cached = i === 1 ? 0 : Math.round(total * 0.8);
    const uncached = total - cached;
    rows.push({
      step_index: i,
      type: 'PLANNER_RESPONSE',
      model: 'gemini-4-neon-high',
      created_at: `2026-12-09T06:00:${String(i * 2).padStart(2, '0')}Z`,
      input_tokens: uncached,
      cache_read_tokens: cached,
      output_tokens: 800,
    });
  }

  const report = analyzeTranscriptText(makeJsonl(rows), VALID_UUID, TEST_CONFIG);
  assert.equal(report.context_window, 1_000_000);
  assert.equal(report.totals.current_context, 310_000);
  closeTo(report.ctx_window_pct, 31.0, 0.05);
  assert.equal(report.perf_zone, 'red');
  assert.equal(report.optimum.perf_zone, 'red');
  assert.equal(report.optimum.state, 'new');
  assert.equal(report.optimum.label, 'Nên tạo mới');
  assert.ok(report.optimum.score < 25, `Expected score < 25, got ${report.optimum.score}`);
  assert.match(report.optimum.perf_advice, /Handoff/i);
  assert.match(report.optimum.perf_advice, /mới/i);
});

test('GC-04b: yellow perf_zone (150K..299K) and early red session (n < 4, >= perfCrit) warn properly', () => {
  const yellowJsonl = makeJsonl([
    { step_index: 0, type: 'USER_INPUT', created_at: '2026-12-09T06:00:00Z', content: 'Mid session' },
    {
      step_index: 1,
      type: 'PLANNER_RESPONSE',
      model: 'gemini-4-hydrogen-xhigh',
      created_at: '2026-12-09T06:00:02Z',
      input_tokens: 160_000,
      cache_read_tokens: 0,
      output_tokens: 500,
    },
  ]);
  const yellowReport = analyzeTranscriptText(yellowJsonl, VALID_UUID, TEST_CONFIG);
  assert.equal(yellowReport.perf_zone, 'yellow');
  closeTo(yellowReport.ctx_window_pct, 16.0, 0.05);
  assert.equal(yellowReport.cache_miss_count, 0);
  assert.doesNotMatch(yellowReport.optimum.reason, /vừa mất cache/, 'Initial cold-start Step 1 must not trigger cache-reset penalty');

  const earlyCritJsonl = makeJsonl([
    { step_index: 0, type: 'USER_INPUT', created_at: '2026-12-09T06:00:00Z', content: 'Huge first prompt' },
    {
      step_index: 1,
      type: 'PLANNER_RESPONSE',
      model: 'gemini-4-neon-high',
      created_at: '2026-12-09T06:00:02Z',
      input_tokens: 310_000,
      cache_read_tokens: 0,
      output_tokens: 500,
    },
  ]);
  const earlyCritReport = analyzeTranscriptText(earlyCritJsonl, VALID_UUID, TEST_CONFIG);
  assert.equal(earlyCritReport.perf_zone, 'red');
  assert.equal(earlyCritReport.optimum.state, 'new');
  assert.ok(earlyCritReport.optimum.score < 25);
});

test('GC-05: optimum score penalizes sudden cache drop and explains reset step without USD text', () => {
  const rows = [
    { step_index: 0, type: 'USER_INPUT', created_at: '2026-12-09T06:00:00Z', content: 'Cache drop test' },
    {
      step_index: 1,
      type: 'PLANNER_RESPONSE',
      model: 'gemini-4-neon-high',
      created_at: '2026-12-09T06:00:01Z',
      input_tokens: 60_000,
      cache_read_tokens: 0,
      output_tokens: 500,
    },
    {
      step_index: 2,
      type: 'PLANNER_RESPONSE',
      model: 'gemini-4-neon-high',
      created_at: '2026-12-09T06:00:02Z',
      input_tokens: 8_000,
      cache_read_tokens: 72_000,
      output_tokens: 500,
    },
    {
      step_index: 3,
      type: 'PLANNER_RESPONSE',
      model: 'gemini-4-neon-high',
      created_at: '2026-12-09T06:00:03Z',
      input_tokens: 8_000,
      cache_read_tokens: 72_000,
      output_tokens: 500,
    },
    {
      step_index: 4,
      type: 'PLANNER_RESPONSE',
      model: 'gemini-4-neon-high',
      created_at: '2026-12-09T06:00:04Z',
      input_tokens: 75_000,
      cache_read_tokens: 5_000,
      output_tokens: 500,
    },
  ];

  const report = analyzeTranscriptText(makeJsonl(rows), VALID_UUID, TEST_CONFIG);
  assert.match(report.optimum.reason, /vừa mất cache ở bước #4/);
  assert.doesNotMatch(report.optimum.reason, /\$/);
});

test('GC-06: resolves model contextWindows (Gemini 1M, Claude 200K, unknown default 1M) and custom config thresholds', () => {
  const makeSingleModelReport = (model, tokens, cfg = TEST_CONFIG) =>
    analyzeTranscriptText(
      makeJsonl([
        { step_index: 0, type: 'USER_INPUT', created_at: '2026-12-09T06:00:00Z', content: 'Model window test' },
        {
          step_index: 1,
          type: 'PLANNER_RESPONSE',
          model,
          created_at: '2026-12-09T06:00:02Z',
          input_tokens: tokens,
          cache_read_tokens: 0,
          output_tokens: 500,
        },
      ]),
      VALID_UUID,
      cfg,
    );

  const geminiReport = makeSingleModelReport('gemini-4-neon-high', 100_000);
  assert.equal(geminiReport.context_window, 1_000_000);
  closeTo(geminiReport.ctx_window_pct, 10.0, 0.05);
  assert.equal(geminiReport.perf_zone, 'green');

  const claudeReport = makeSingleModelReport('claude-sonnet-4', 100_000);
  assert.equal(claudeReport.context_window, 200_000);
  closeTo(claudeReport.ctx_window_pct, 50.0, 0.05);
  assert.equal(claudeReport.perf_zone, 'green');

  const unknownReport = makeSingleModelReport('experimental-model-x', 100_000);
  assert.equal(unknownReport.context_window, 1_000_000);
  closeTo(unknownReport.ctx_window_pct, 10.0, 0.05);

  // Changing perfWarn / perfCrit in config shifts perf_zone without code changes
  const tighterConfig = {
    ...TEST_CONFIG,
    perfWarn: 80_000,
    perfCrit: 100_000,
  };
  const shifted = makeSingleModelReport('gemini-4-neon-high', 100_000, tighterConfig);
  assert.equal(shifted.perf_zone, 'red');
  assert.equal(shifted.optimum.state, 'new');
});

test('FM-01: returns error no-transcript cleanly for 0-byte or missing transcript file', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'pulse-test-'));
  try {
    const emptyFile = join(dir, 'empty.jsonl');
    writeFileSync(emptyFile, '', 'utf8');

    const resEmpty = await analyzeTranscriptFile(emptyFile, VALID_UUID, TEST_CONFIG);
    assert.equal(resEmpty.error, 'no-transcript');

    const resMissing = await analyzeTranscriptFile(join(dir, 'missing.jsonl'), VALID_UUID, TEST_CONFIG);
    assert.equal(resMissing.error, 'no-transcript');
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('FM-02: ignores truncated/corrupted trailing JSONL line while keeping valid lines', () => {
  const jsonl =
    JSON.stringify({
      step_index: 0,
      type: 'USER_INPUT',
      created_at: '2026-12-09T06:00:00Z',
      content: 'Valid prompt',
    }) +
    '\n' +
    JSON.stringify({
      step_index: 1,
      type: 'PLANNER_RESPONSE',
      model: 'gemini-4-neon-high',
      created_at: '2026-12-09T06:00:02Z',
      input_tokens: 10_000,
      cache_read_tokens: 0,
      output_tokens: 500,
    }) +
    '\n{"step_index":2,"type":"PLANNER_RESPONSE","input_tok';

  const report = analyzeTranscriptText(jsonl, VALID_UUID, TEST_CONFIG);
  assert.equal(report.user_turn_count, 1);
  assert.equal(report.steps.length, 1);
  assert.equal(report.totals.input_tokens, 10_000);
});

test('FM-03: rejects empty or path-traversal conversationId without accessing disk', async () => {
  assert.equal(isValidConversationId(''), false);
  assert.equal(isValidConversationId('../../etc/passwd'), false);
  assert.equal(isValidConversationId(VALID_UUID), true);

  const badResult = await analyzeTranscriptFile('/nonexistent/should/never/read', '../../etc/passwd', TEST_CONFIG);
  assert.equal(badResult.error, 'no-conversation');
});

test('FM-04: handles PLANNER_RESPONSE without token usage without NaN or division by zero', () => {
  const jsonl = makeJsonl([
    { step_index: 0, type: 'USER_INPUT', created_at: '2026-12-09T06:00:00Z', content: 'Unmetered check' },
    {
      step_index: 1,
      type: 'PLANNER_RESPONSE',
      model: 'custom-unmetered',
      created_at: '2026-12-09T06:00:01Z',
      input_tokens: null,
      cache_read_tokens: null,
      output_tokens: null,
      tool_calls: [{ name: 'read_file', args: { Path: '"c:\\test\\file.md"' } }],
    },
  ]);

  const report = analyzeTranscriptText(jsonl, VALID_UUID, TEST_CONFIG);
  assert.equal(report.model_step_count, 1);
  assert.equal(report.token_step_count, 0);
  assert.equal(report.models[0].unmetered_steps, 1);
  assert.equal(report.totals.base_context, 0);
  assert.equal(report.totals.current_context, 0);
  assert.equal(report.totals.session_growth, 0);
  assert.equal(report.totals.tokens_saved_by_cache, 0);
  assert.equal(report.totals.cache_hit_pct, 0);
  assert.equal(Number.isNaN(report.optimum.score), false);
  assert.equal(report.tools[0].name, 'read_file');
  assert.equal(report.tools[0].count, 1);
  assert.equal(report.steps[0].tool_details[0].summary, 'file.md');
});

test('FM-05 & loadConfig: config.json loads Pure Token schema and index.html esc() neutralizes XSS', async () => {
  const jsonl = makeJsonl([
    {
      step_index: 0,
      type: 'USER_INPUT',
      created_at: '2026-12-09T06:00:00Z',
      content: '<USER_REQUEST>\nTest <script>alert(1)</script> prompt\n</USER_REQUEST>',
    },
  ]);
  const report = analyzeTranscriptText(jsonl, VALID_UUID, TEST_CONFIG);
  assert.match(report.title, /<script>alert\(1\)<\/script>/);

  const html = readFileSync(new URL('../sidecars/pulse/index.html', import.meta.url), 'utf8');
  const escMatch = html.match(/const esc = \(s\) => ([\s\S]*?);\r?\n/);
  assert.ok(escMatch, 'index.html must define const esc');
  const escFn = new Function('s', `return (${escMatch[1]});`);
  assert.equal(
    escFn('<script>alert("xss\'&")</script>'),
    '&lt;script&gt;alert(&quot;xss&#39;&amp;&quot;)&lt;/script&gt;',
  );

  const cfg = await loadConfig(new URL('../sidecars/pulse/config.json', import.meta.url));
  assert.equal(cfg.perfWarn, 150_000);
  assert.equal(cfg.perfCrit, 300_000);
  assert.equal(cfg.contextWindows.default, 1_000_000);
  assert.equal(cfg.contextWindows.claude, 200_000);
  assert.equal('usdToVnd' in cfg, false);
  assert.equal('modelPricing' in cfg, false);
});

test('Compaction resilience: handles context shrink after /compact immediately', () => {
  const jsonl = makeJsonl([
    { step_index: 0, type: 'USER_INPUT', created_at: '2026-12-09T06:00:00Z', content: 'Long chat' },
    {
      step_index: 1,
      type: 'PLANNER_RESPONSE',
      model: 'gemini-4-hydrogen-xhigh',
      created_at: '2026-12-09T06:00:01Z',
      input_tokens: 25_000,
      cache_read_tokens: 0,
      output_tokens: 400,
    },
    {
      step_index: 2,
      type: 'PLANNER_RESPONSE',
      model: 'gemini-4-hydrogen-xhigh',
      created_at: '2026-12-09T06:00:02Z',
      input_tokens: 50_000,
      cache_read_tokens: 270_000,
      output_tokens: 400,
    },
    {
      step_index: 3,
      type: 'PLANNER_RESPONSE',
      model: 'gemini-4-hydrogen-xhigh',
      created_at: '2026-12-09T06:00:03Z',
      input_tokens: 60_000,
      cache_read_tokens: 0,
      output_tokens: 300,
    },
  ]);

  const report = analyzeTranscriptText(jsonl, VALID_UUID, TEST_CONFIG);
  assert.equal(report.totals.base_context, 25_000);
  assert.equal(report.totals.current_context, 60_000);
  assert.equal(report.totals.session_growth, 35_000);
  assert.equal(report.perf_zone, 'green');
});

test('analyzeTranscriptFile: parses a real multi-step JSONL file on disk end-to-end', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'pulse-e2e-'));
  try {
    const file = join(dir, 'transcript.jsonl');
    writeFileSync(
      file,
      makeJsonl([
        { step_index: 0, type: 'USER_INPUT', created_at: '2026-12-09T06:00:00Z', content: 'Run E2E check' },
        {
          step_index: 1,
          type: 'PLANNER_RESPONSE',
          model: 'gemini-4-hydrogen-high',
          created_at: '2026-12-09T06:00:03Z',
          input_tokens: 15_000,
          cache_read_tokens: 0,
          output_tokens: 400,
        },
      ]),
      'utf8',
    );
    const res = await analyzeTranscriptFile(file, VALID_UUID, TEST_CONFIG);
    assert.equal(res.ok, true);
    assert.equal(res.primary_model, 'gemini-4-hydrogen-high');
    assert.equal(res.context_window, 1_000_000);
    assert.equal(res.user_turn_count, 1);
    assert.equal(res.totals.total_tokens, 15_400);
    assert.equal(res.totals.base_context, 15_000);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('Phase 3 UI Contract: Pure Token, Progressive Disclosure, 0 external URLs, consolidated model pill, and SVG chart', () => {
  const html = readFileSync(new URL('../sidecars/pulse/index.html', import.meta.url), 'utf8');

  // 1. Offline & Zero External URLs
  assert.doesNotMatch(html, /https?:\/\//i, 'index.html must not contain external http(s) URLs');
  assert.doesNotMatch(html, /src=["']\/\//i, 'index.html must not contain protocol-relative CDN URLs');

  // 2. Pure Token (no USD pricing remnants, no unused CSV export)
  assert.doesNotMatch(html, /fmtUsd|total_cost|cache_saved.*\$|usdToVnd/i);
  assert.doesNotMatch(html, /btnExportCsv|Xuất CSV|exportCsv/i, 'CSV export should be removed in Pure Token v1.0');

  // 3. Progressive Disclosure & key Nhịp 3A/3B UI elements
  assert.match(html, /Nền mặc định \(Step 1\)/);
  assert.match(html, /Phát sinh/);
  assert.match(html, /Copy Handoff/);
  assert.doesNotMatch(html, /1-Click Copy Prompt Handoff/i, 'Button label should be concise (Copy Handoff)');
  assert.match(html, /class="hero-action"/, 'Copy Handoff button should live in Hero right action slot');
  assert.match(html, /class="diag-chip/, 'Threshold and optimum diagnostics should render as colored chips');
  assert.match(html, /Chi tiết kỹ thuật &amp; Biểu đồ|Chi tiết kỹ thuật & Biểu đồ/);
  assert.match(html, /Cài đặt hiển thị &amp; Giao diện|Cài đặt hiển thị & Giao diện/);
  assert.match(html, /type="color"/, 'UI should provide color customization pickers');
  assert.match(html, /\^#\[0-9a-f\]\{6\}\$/i, 'Custom hex colors from localStorage must be strictly validated');
  assert.match(html, /<svg\b/i);
  assert.match(html, /Steps/i);
  assert.match(html, /Turns/i);
  assert.match(html, /Tools/i);

  // 3a. Model pill consolidated on topbar (+N tooltip) and not duplicated in statusHeader
  assert.match(html, /modelBadge\.title\s*=/, 'Topbar modelBadge must set tooltip for switched models');
  assert.match(html, /\(\+\$\{extraCount\}\)/, 'Topbar modelBadge must show compact (+N) when models switched');
  assert.doesNotMatch(html, /switchedModel/, 'Status card header must not render duplicate model text');

  // 3b. fmtTok handles negative deltas cleanly (e.g. -260000 -> -260.0K)
  const fmtTokMatch = html.match(/function fmtTok\(n\) \{([\s\S]*?)\r?\n\s*\}/);
  assert.ok(fmtTokMatch, 'index.html must define fmtTok()');
  const fmtTokFn = new Function('n', fmtTokMatch[1]);
  assert.equal(fmtTokFn(-260_000), '-260.0K');
  assert.equal(fmtTokFn(1_000_000), '1.00M');

  // 4. Light / Dark theme sync
  assert.match(html, /prefers-color-scheme:\s*dark/);
  assert.match(html, /vscode-dark|vscode-light|vscode-editor-background/);

  // 5. Valid JS syntax in inline <script> and no inline event handlers
  assert.doesNotMatch(html, /\son(click|load|error|mouseover|change)\s*=/i);
  const scriptMatches = [...html.matchAll(/<script>([\s\S]*?)<\/script>/gi)];
  assert.equal(scriptMatches.length, 1, 'index.html should contain exactly one inline <script> block');
  assert.doesNotThrow(() => new Function(scriptMatches[0][1]), 'index.html inline script must parse cleanly');

  // 7. Polling recovery & Theme non-locking regressions (from Audit)
  const showBannerFnMatch = html.match(/function showBanner\([\s\S]*?\r?\n\s*\}/);
  assert.ok(showBannerFnMatch, 'index.html must define showBanner()');
  assert.match(showBannerFnMatch[0], /lastSig\s*=\s*''/, 'showBanner() must reset lastSig to prevent polling error deadlock');

  const syncThemeFnMatch = html.match(/function syncThemeTone\([\s\S]*?\r?\n\s*\}/);
  assert.ok(syncThemeFnMatch, 'index.html must define syncThemeTone()');
  assert.match(syncThemeFnMatch[0], /delete\s+document\.documentElement\.dataset\.pulseTone/, 'syncThemeTone() must clear stale data-pulse-tone before resolving theme');

  const renderSettingsMatch = html.match(/function renderSettings\([\s\S]*?\r?\n\s*\}/);
  assert.ok(renderSettingsMatch, 'index.html must define renderSettings()');
  assert.doesNotMatch(renderSettingsMatch[0], /accSettings\.contains\(document\.activeElement\)/, 'renderSettings() must only skip input sync when threshold inputs themselves are focused');
  assert.match(renderSettingsMatch[0], /document\.activeElement\s*===\s*inpPerfWarn/);

  // 8. CSS theme/color shadowing guard & color helper runtime checks (Phase 3B Audit)
  assert.doesNotMatch(
    html,
    /(?:^|,\s*)body\.vscode-(?:light|dark|high-contrast)\s*[,{]/m,
    'Theme tokens must live on <html>, never directly on body.vscode-*, so inline custom colors on <html> are never shadowed',
  );
  const validHexMatch = html.match(/function validHex\(v\) \{([\s\S]*?)\r?\n\s*\}/);
  assert.ok(validHexMatch, 'index.html must define validHex()');
  const validHexFn = new Function('v', `const HEX_COLOR_RE = /^#[0-9a-f]{6}$/i;\n${validHexMatch[1]}`);
  assert.equal(validHexFn('#2563EB'), '#2563eb');
  assert.equal(validHexFn('red; background:url(evil)'), '');
  assert.equal(validHexFn('#fff'), '');

  const hexToRgbMatch = html.match(/function hexToRgb\(hex\) \{([\s\S]*?)\r?\n      \}/);
  const pickContrastMatch = html.match(/function pickContrastFg\(hex\) \{([\s\S]*?)\r?\n      \}/);
  assert.ok(hexToRgbMatch && pickContrastMatch, 'index.html must define hexToRgb() and pickContrastFg()');
  const pickContrastFn = new Function(
    'hex',
    `const HEX_COLOR_RE = /^#[0-9a-f]{6}$/i;\nfunction validHex(v){${validHexMatch[1]}}\nfunction hexToRgb(hex){${hexToRgbMatch[1]}}\n${pickContrastMatch[1]}`,
  );
  assert.equal(pickContrastFn('#facc15'), '#0f172a');
  assert.equal(pickContrastFn('#1d4ed8'), '#ffffff');
});

test('Edge cases: fractional config < 1 falls back cleanly and zero-input output step does not zero current_context', () => {
  const report = analyzeTranscriptText(
    makeJsonl([
      { step_index: 0, type: 'USER_INPUT', created_at: '2026-12-09T06:00:00Z', content: 'Check edge cases' },
      {
        step_index: 1,
        type: 'PLANNER_RESPONSE',
        model: 'gemini-4-neon-high',
        created_at: '2026-12-09T06:00:01Z',
        input_tokens: 40_000,
        cache_read_tokens: 0,
        output_tokens: 500,
      },
      {
        step_index: 2,
        type: 'PLANNER_RESPONSE',
        model: 'gemini-4-neon-high',
        created_at: '2026-12-09T06:00:02Z',
        input_tokens: 0,
        cache_read_tokens: 0,
        output_tokens: 200,
      },
    ]),
    VALID_UUID,
    { perfWarn: 0.5, perfCrit: 0.9, contextWindows: { '': 999, default: 0.4 } },
  );

  assert.equal(report.perf_warn, 150_000);
  assert.equal(report.perf_crit, 300_000);
  assert.equal(report.context_window, 1_000_000);
  assert.equal(report.totals.base_context, 40_000);
  assert.equal(report.totals.current_context, 40_000);
});

test('Phase 3B polish: Yellow zone (268.9K, high cache 96%) stays "Sắp tới hạn" instead of prematurely "Nên tạo mới"', () => {
  const rows = [
    { step_index: 0, type: 'USER_INPUT', created_at: '2026-12-09T06:00:00Z', content: 'Long tool run' },
  ];
  for (let i = 1; i <= 41; i++) {
    const total = Math.round(21_700 + ((268_900 - 21_700) * (i - 1)) / 40);
    const cached = i === 1 ? 0 : Math.round(total * 0.96);
    const uncached = total - cached;
    rows.push({
      step_index: i,
      type: 'PLANNER_RESPONSE',
      model: 'gemini-4-hydrogen-xhigh',
      created_at: `2026-12-09T06:${String(Math.floor(i / 60)).padStart(2, '0')}:${String(i % 60).padStart(2, '0')}Z`,
      input_tokens: uncached,
      cache_read_tokens: cached,
      output_tokens: 600,
    });
  }

  const report = analyzeTranscriptText(makeJsonl(rows), VALID_UUID, TEST_CONFIG);
  assert.equal(report.perf_zone, 'yellow');
  assert.equal(report.optimum.state, 'near');
  assert.equal(report.optimum.label, 'Sắp tới hạn');
  assert.ok(report.optimum.score >= 25 && report.optimum.score < 55, `Expected yellow-zone score in [25, 55), got ${report.optimum.score}`);
});

test('Phase 3B polish: extracts readable title when first USER_INPUT uses @[Quote] block', () => {
  const quoteOnly = makeJsonl([
    {
      step_index: 0,
      type: 'USER_INPUT',
      created_at: '2026-12-09T07:15:40Z',
      content:
        '<USER_REQUEST>\n@[Quote] \n</USER_REQUEST>\n<ADDITIONAL_METADATA>\n@[Quote] is a [Text Block]:\nNạp handoff và tiếp tục Phase 3 cho Session Pulse\n</ADDITIONAL_METADATA>',
    },
  ]);
  const r1 = analyzeTranscriptText(quoteOnly, VALID_UUID, TEST_CONFIG);
  assert.equal(r1.title, 'Nạp handoff và tiếp tục Phase 3 cho Session Pulse');

  const quotePrefix = makeJsonl([
    {
      step_index: 0,
      type: 'USER_INPUT',
      created_at: '2026-12-09T07:20:00Z',
      content: '<USER_REQUEST>\n@[Quote] ok, sửa nút Copy Handoff nhé\n</USER_REQUEST>',
    },
  ]);
  const r2 = analyzeTranscriptText(quotePrefix, VALID_UUID, TEST_CONFIG);
  assert.equal(r2.title, 'ok, sửa nút Copy Handoff nhé');
});

test('Phase 3C UX Polish: fetchConversationTitle enforces loopback-only LS address and extracts title/summary safely', async () => {
  const calls = [];
  const mockFetch = async (url, init) => {
    calls.push({ url, init });
    return {
      ok: true,
      async json() {
        return {
          id: VALID_UUID,
          annotations: { title: '  UX Polish Phase 3 Session Pulse  ' },
          state: { summary: 'Fallback summary text' },
        };
      },
    };
  };

  // 1. Valid localhost returns annotations.title with required Connect headers
  const title1 = await fetchConversationTitle(VALID_UUID, {
    env: { ANTIGRAVITY_LS_ADDRESS: 'localhost:5387', ANTIGRAVITY_CSRF_TOKEN: 'tok-123' },
    fetchImpl: mockFetch,
  });
  assert.equal(title1, 'UX Polish Phase 3 Session Pulse');
  assert.equal(calls.length, 1);
  assert.equal(calls[0].url, 'http://localhost:5387/product.v1.ConversationService/GetConversation');
  assert.equal(calls[0].init.redirect, 'error');
  assert.equal(calls[0].init.headers['Connect-Protocol-Version'], '1');
  assert.equal(calls[0].init.headers['x-antigravity-csrf-token'], 'tok-123');

  // 2. Falls back to state.summary when annotations.title is empty or non-string
  const summaryFetch = async () => ({
    ok: true,
    async json() {
      return { annotations: { title: { unexpected: true } }, state: { summary: 'Summary fallback title' } };
    },
  });
  const title2 = await fetchConversationTitle(VALID_UUID, {
    env: { ANTIGRAVITY_LS_ADDRESS: '127.0.0.1:6123', ANTIGRAVITY_CSRF_TOKEN: 'tok-123' },
    fetchImpl: summaryFetch,
  });
  assert.equal(title2, 'Summary fallback title');

  // 3. Rejects non-loopback addresses without firing network calls (Security Guardrail)
  let externalCalled = false;
  const guardFetch = async () => {
    externalCalled = true;
    return { ok: true, async json() { return { annotations: { title: 'Should not happen' } }; } };
  };
  for (const badAddr of ['evil.example.com:443', '10.0.0.5:5387', '0.0.0.0:5387', 'localhost:99999', 'http://localhost:5387']) {
    const blocked = await fetchConversationTitle(VALID_UUID, {
      env: { ANTIGRAVITY_LS_ADDRESS: badAddr, ANTIGRAVITY_CSRF_TOKEN: 'tok-123' },
      fetchImpl: guardFetch,
    });
    assert.equal(blocked, null, `Expected non-loopback/malformed address "${badAddr}" to be blocked`);
  }
  assert.equal(externalCalled, false, 'fetchImpl must never be called for non-loopback addresses');

  // 4. Missing env vars, bad UUID, or network failure return null gracefully
  assert.equal(await fetchConversationTitle(VALID_UUID, { env: {}, fetchImpl: guardFetch }), null);
  assert.equal(
    await fetchConversationTitle('../../etc/passwd', {
      env: { ANTIGRAVITY_LS_ADDRESS: '127.0.0.1:5387', ANTIGRAVITY_CSRF_TOKEN: 'tok-123' },
      fetchImpl: guardFetch,
    }),
    null,
  );
  const failFetch = async () => { throw new Error('ECONNREFUSED'); };
  assert.equal(
    await fetchConversationTitle(VALID_UUID, {
      env: { ANTIGRAVITY_LS_ADDRESS: '[::1]:5387', ANTIGRAVITY_CSRF_TOKEN: 'tok-123' },
      fetchImpl: failFetch,
    }),
    null,
  );

  // 5. Aborts cleanly via AbortController when LS stalls past timeoutMs
  let sawAbort = false;
  const hangingFetch = (_url, init) => new Promise((_resolve, reject) => {
    init.signal.addEventListener('abort', () => {
      sawAbort = true;
      reject(new Error('Aborted'));
    });
  });
  const timedOut = await fetchConversationTitle(VALID_UUID, {
    env: { ANTIGRAVITY_LS_ADDRESS: '127.0.0.1:5387', ANTIGRAVITY_CSRF_TOKEN: 'tok-123' },
    fetchImpl: hangingFetch,
    timeoutMs: 200,
  });
  assert.equal(timedOut, null);
  assert.equal(sawAbort, true);
});

test('Phase 3C UX Polish: neutral copywriting, WCAG AA contrast/typography, in-button Copy Handoff, and Ultra-Lean prompt', () => {
  // 1. Analyzer neutral copywriting (no "vùng Đỏ/Vàng/Xanh")
  const heavyRows = [
    { step_index: 0, type: 'USER_INPUT', created_at: '2026-12-09T06:00:00Z', content: 'Neutral copy check' },
  ];
  for (let i = 1; i <= 5; i++) {
    heavyRows.push({
      step_index: i,
      type: 'PLANNER_RESPONSE',
      model: 'gemini-4-neon-high',
      created_at: `2026-12-09T06:00:0${i}Z`,
      input_tokens: 320_000,
      cache_read_tokens: 0,
      output_tokens: 500,
    });
  }
  const redReport = analyzeTranscriptText(makeJsonl(heavyRows), VALID_UUID, TEST_CONFIG);
  assert.doesNotMatch(redReport.optimum.perf_advice, /vùng\s+(đỏ|vàng|xanh)|hiệu suất đỏ/i);
  assert.doesNotMatch(redReport.optimum.reason, /vùng\s+(đỏ|vàng|xanh)/i);
  assert.match(redReport.optimum.reason, /Ngữ cảnh quá tải/);

  // 2. index.html typography, WCAG AA contrast, copywriting, in-button feedback, Ultra-Lean prompt, fallback #shortId
  const html = readFileSync(new URL('../sidecars/pulse/index.html', import.meta.url), 'utf8');
  assert.match(html, /font-size:\s*14px;/, 'Body font-size must be bumped to 14px');
  assert.match(html, /--fallback-dim:\s*#475569;/, 'Light mode secondary text must use WCAG AA #475569');
  assert.match(html, /--fallback-dim:\s*#cbd5e1;/, 'Dark mode secondary text must use WCAG AA #cbd5e1');
  assert.match(html, /--dim:\s*var\(--fallback-dim\);/, 'Body --dim must use WCAG AA fallback-dim directly');

  assert.doesNotMatch(html, /vùng\s+(?:đỏ|vàng|xanh)|Vàng ≥|Đỏ ≥/i, 'Old zone wording must be replaced');
  assert.doesNotMatch(html, /\bOptimum\s/, 'Old Optimum UI label must be replaced with Sức khỏe:');
  assert.match(html, /Ngữ cảnh nhẹ/);
  assert.match(html, /Ngữ cảnh cao/);
  assert.match(html, /Ngữ cảnh quá tải/);
  assert.match(html, /Sức khỏe:/);
  assert.match(html, /Cảnh báo ≥/);
  assert.match(html, /Quá tải ≥/);

  // In-button green copied state (2500ms, no layout push)
  assert.match(html, /✓ Đã copy!/);
  assert.match(html, /classList\.add\(['"]copied['"]\)/);
  assert.match(html, /2500/);

  // Ultra-Lean handoff prompt (v3.0 generalized presets: universal default + file + custom)
  assert.match(html, /function buildHandoffPrompt\(/);
  assert.match(html, /STORAGE_HANDOFF_KEY\s*=\s*['"]sessionPulse\.handoffConfig\.v1['"]/);

  // Fallback short ID display + main.mjs GetConversation wiring
  assert.match(html, /title_source\s*!==\s*['"]api['"]/);
  const mainJs = readFileSync(new URL('../sidecars/pulse/main.mjs', import.meta.url), 'utf8');
  assert.match(mainJs, /fetchConversation(?:Title|Meta)/);
  assert.match(mainJs, /title_source/);
});

test('Phase 4 Bundle Contract: plugin.json v1.0.2 schema, square SVG logo, and session-health SKILL.md', () => {
  // 1. plugin.json strict manifest schema
  const manifest = JSON.parse(readFileSync(new URL('../plugin.json', import.meta.url), 'utf8'));
  const allowedTopLevelKeys = new Set([
    'name',
    'displayName',
    'version',
    'description',
    'logo',
    'suggestedPrompts',
    'author',
    'homepage',
    'repository',
    'disabled',
  ]);
  for (const key of Object.keys(manifest)) {
    assert.ok(allowedTopLevelKeys.has(key), `Unexpected top-level key in plugin.json: ${key}`);
  }
  assert.equal(manifest.name, 'session-pulse');
  assert.equal(manifest.version, '3.0.0');
  assert.equal(manifest.logo, 'assets/logo.svg');
  assert.ok(Array.isArray(manifest.suggestedPrompts) && manifest.suggestedPrompts.length === 3);

  // 2. Square vector logo.svg with standard SVG xmlns and zero external links/scripts
  const logoSvg = readFileSync(new URL('../assets/logo.svg', import.meta.url), 'utf8');
  assert.match(logoSvg, /<svg\b[^>]*xmlns="http:\/\/www\.w3\.org\/2000\/svg"[^>]*viewBox="0 0 128 128"/);
  const logoWithoutXmlns = logoSvg.replace(/xmlns="http:\/\/www\.w3\.org\/2000\/svg"/g, '');
  assert.doesNotMatch(logoWithoutXmlns, /https?:\/\/|<script\b|\bon[a-z]+\s*=/i, 'logo.svg must be static and offline');

  // 3. skills/session-health/SKILL.md valid frontmatter & clean portable instructions
  const skillMd = readFileSync(new URL('../skills/session-health/SKILL.md', import.meta.url), 'utf8');
  assert.match(skillMd, /^---\r?\n[\s\S]*?\bname:\s*session-health\b[\s\S]*?\bdescription:\s*.+[\s\S]*?\r?\n---/);
  assert.match(skillMd, /check_health\.mjs/);
  assert.doesNotMatch(skillMd, /https?:\/\//i, 'Skill must stay offline');
});

test('Phase 4 Skill Helper: buildHealthSummary & check_health.mjs compute top heavy steps, tools, and guard invalid IDs', async () => {
  const { buildHealthSummary, runHealthCheck } = await import('../skills/session-health/scripts/check_health.mjs');

  const dir = mkdtempSync(join(tmpdir(), 'pulse-skill-'));
  try {
    const brainRoot = join(dir, 'antigravity', 'brain', VALID_UUID, '.system_generated', 'logs');
    const { mkdirSync } = await import('node:fs');
    mkdirSync(brainRoot, { recursive: true });
    const transcriptFile = join(brainRoot, 'transcript.jsonl');
    writeFileSync(
      transcriptFile,
      makeJsonl([
        { step_index: 0, type: 'USER_INPUT', created_at: '2026-12-09T06:00:00Z', content: 'Audit heavy steps' },
        {
          step_index: 1,
          type: 'PLANNER_RESPONSE',
          model: 'gemini-4-neon-high',
          created_at: '2026-12-09T06:00:02Z',
          input_tokens: 20_000,
          cache_read_tokens: 0,
          output_tokens: 500,
          tool_calls: [{ name: 'read_file', args: { Path: '"a.md"' } }],
        },
        {
          step_index: 2,
          type: 'PLANNER_RESPONSE',
          model: 'gemini-4-neon-high',
          created_at: '2026-12-09T06:00:04Z',
          input_tokens: 90_000,
          cache_read_tokens: 20_000,
          output_tokens: 1_200,
          tool_calls: [{ name: 'run_command', args: { toolSummary: 'Heavy build log' } }],
        },
        {
          step_index: 3,
          type: 'PLANNER_RESPONSE',
          model: 'gemini-4-neon-high',
          created_at: '2026-12-09T06:00:06Z',
          input_tokens: 50_000,
          cache_read_tokens: 110_000,
          output_tokens: 800,
          tool_calls: [{ name: 'read_file', args: { Path: '"b.md"' } }],
        },
        {
          step_index: 4,
          type: 'PLANNER_RESPONSE',
          model: 'gemini-4-neon-high',
          created_at: '2026-12-09T06:00:08Z',
          input_tokens: 10_000,
          cache_read_tokens: 160_000,
          output_tokens: 400,
        },
      ]),
      'utf8',
    );

    const res = await runHealthCheck(VALID_UUID, {
      geminiDir: dir,
      env: {},
    });
    assert.equal(res.ok, true);
    assert.equal(res.active_model, 'gemini-4-neon-high');
    assert.equal(res.current_context, 170_000);
    assert.equal(res.base_context, 20_000);
    assert.equal(res.session_growth, 150_000);
    assert.equal(res.perf_zone, 'yellow');
    assert.equal(res.top_heavy_steps.length, 3);
    // Step 2 had largest positive growth (+90,000), Step 3 second (+50,000), Step 1 third (+20,000)
    assert.equal(res.top_heavy_steps[0].step_index, 2);
    assert.equal(res.top_heavy_steps[0].delta_context, 90_000);
    assert.equal(res.top_heavy_steps[1].step_index, 3);
    assert.equal(res.top_tools[0].name, 'read_file');
    assert.equal(res.top_tools[0].count, 2);
    assert.equal(typeof res.recommendation, 'string');
    assert.equal('total_cost' in res, false);

    // Invalid / traversal conversationId blocked safely
    const bad = await runHealthCheck('../../etc/passwd', { geminiDir: dir, env: {} });
    assert.equal(bad.ok, false);
    assert.equal(bad.error, 'no-conversation');

    // Missing transcript handled cleanly
    const missing = await runHealthCheck('22222222-3333-4444-8555-666666666666', { geminiDir: dir, env: {} });
    assert.equal(missing.ok, false);
    assert.equal(missing.error, 'no-transcript');

    // Pure summary helper smoke check & compaction negative-delta exclusion
    const rawReport = analyzeTranscriptText(readFileSync(transcriptFile, 'utf8'), VALID_UUID, TEST_CONFIG);
    const summary = buildHealthSummary(rawReport);
    assert.equal(summary.health_score, rawReport.optimum.score);

    const compactedReport = analyzeTranscriptText(
      makeJsonl([
        { step_index: 0, type: 'USER_INPUT', created_at: '2026-12-09T06:00:00Z', content: 'Compacted chat' },
        { step_index: 1, type: 'PLANNER_RESPONSE', model: 'gemini-4-neon-high', created_at: '2026-12-09T06:00:01Z', input_tokens: 100_000, cache_read_tokens: 0, output_tokens: 400 },
        { step_index: 2, type: 'PLANNER_RESPONSE', model: 'gemini-4-neon-high', created_at: '2026-12-09T06:00:02Z', input_tokens: 30_000, cache_read_tokens: 0, output_tokens: 300 },
      ]),
      VALID_UUID,
      TEST_CONFIG,
    );
    const compactedSummary = buildHealthSummary(compactedReport);
    assert.equal(compactedSummary.top_heavy_steps.length, 1);
    assert.equal(compactedSummary.top_heavy_steps[0].step_index, 1);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('Phase 4.1 UX Polish: Refresh button gives visible spin, ✓ Đã mới / ! Lỗi feedback, and updated tooltip without layout shift', () => {
  const html = readFileSync(new URL('../sidecars/pulse/index.html', import.meta.url), 'utf8');

  // 1. Refresh button markup with fixed min-width & SVG icon
  assert.match(html, /id="btnRefresh"[^>]*class="[^"]*refresh-btn[^"]*"/);
  assert.match(html, /\.refresh-btn\s*\{[\s\S]*?min-width:\s*\d+px;/);
  assert.match(html, /@keyframes\s+pulseSpin/);
  assert.match(html, /\.refresh-btn\.is-loading\s+\.refresh-icon/);

  // 2. Visible states: loading spin (>= 250ms), ✓ Đã mới (1500ms), ! Lỗi (2000ms) using .refresh-label to prevent narrow-width topbar wrap
  assert.match(html, /✓<\/span><span class="refresh-label">Đã mới<\/span>/);
  assert.match(html, /!<\/span><span class="refresh-label">Lỗi<\/span>/);
  assert.doesNotMatch(html, /\.refresh-btn\.refreshed[^{]*\{[^}]*min-width:\s*auto/);
  assert.match(html, /Cập nhật lúc/);
  assert.match(html, /Lỗi làm mới lúc/);
  assert.match(html, /button:not\(:disabled\):hover/);
  assert.match(html, /minSpinMs|250/);
  assert.match(html, /1500/);
  assert.match(html, /2000/);

  // 3. Manual refresh triggers handleManualRefresh while background polling remains silent
  assert.match(html, /function handleManualRefresh\(/);
  assert.match(html, /btnRefresh\.addEventListener\(['"]click['"],\s*handleManualRefresh\)/);
  assert.match(html, /setInterval\([\s\S]*?load\(false\)/);
});

test('GC-07 (v1.0.2): Cache Miss Forensics tracks all 4 causes across entire session and exposes metrics in check_health', async () => {
  const { buildHealthSummary } = await import('../skills/session-health/scripts/check_health.mjs');

  const jsonl = makeJsonl([
    { step_index: 0, type: 'USER_INPUT', created_at: '2026-12-10T06:00:00Z', content: 'Cache forensics test' },
    // Step 1: initial cold start — must NOT be flagged as cache_miss
    {
      step_index: 1,
      type: 'PLANNER_RESPONSE',
      model: 'gemini-4-neon-high',
      created_at: '2026-12-10T06:00:02Z',
      input_tokens: 35_000,
      cache_read_tokens: 0,
      output_tokens: 400,
    },
    // Step 2: warm hit
    {
      step_index: 2,
      type: 'PLANNER_RESPONSE',
      model: 'gemini-4-neon-high',
      created_at: '2026-12-10T06:00:05Z',
      input_tokens: 5_000,
      cache_read_tokens: 45_000,
      output_tokens: 400,
    },
    // Step 3: 1h55m idle gap -> idle_timeout cache miss (64.8K reloaded)
    {
      step_index: 3,
      type: 'PLANNER_RESPONSE',
      model: 'gemini-4-neon-high',
      created_at: '2026-12-10T07:55:05Z',
      input_tokens: 64_800,
      cache_read_tokens: 0,
      output_tokens: 500,
    },
    // Steps 4..7: 4 warm tool steps afterwards — Step 3 miss must still persist in session forensics
    {
      step_index: 4,
      type: 'PLANNER_RESPONSE',
      model: 'gemini-4-neon-high',
      created_at: '2026-12-10T07:55:10Z',
      input_tokens: 4_000,
      cache_read_tokens: 64_800,
      output_tokens: 300,
    },
    {
      step_index: 5,
      type: 'PLANNER_RESPONSE',
      model: 'gemini-4-neon-high',
      created_at: '2026-12-10T07:55:15Z',
      input_tokens: 3_000,
      cache_read_tokens: 68_800,
      output_tokens: 300,
    },
    {
      step_index: 6,
      type: 'PLANNER_RESPONSE',
      model: 'gemini-4-neon-high',
      created_at: '2026-12-10T07:55:20Z',
      input_tokens: 3_000,
      cache_read_tokens: 71_800,
      output_tokens: 300,
    },
    {
      step_index: 7,
      type: 'PLANNER_RESPONSE',
      model: 'gemini-4-neon-high',
      created_at: '2026-12-10T07:55:25Z',
      input_tokens: 3_000,
      cache_read_tokens: 74_800,
      output_tokens: 300,
    },
    // Step 8: model switch -> model_switch cache miss (80K reloaded)
    {
      step_index: 8,
      type: 'PLANNER_RESPONSE',
      model: 'claude-opus-5-5-high',
      created_at: '2026-12-10T07:55:35Z',
      input_tokens: 80_000,
      cache_read_tokens: 0,
      output_tokens: 500,
    },
    // Step 9: compaction -> context_reset cache miss (40K < 80K * 0.65)
    {
      step_index: 9,
      type: 'PLANNER_RESPONSE',
      model: 'claude-opus-5-5-high',
      created_at: '2026-12-10T07:55:40Z',
      input_tokens: 40_000,
      cache_read_tokens: 0,
      output_tokens: 300,
    },
    // Step 10: warm hit
    {
      step_index: 10,
      type: 'PLANNER_RESPONSE',
      model: 'claude-opus-5-5-high',
      created_at: '2026-12-10T07:55:45Z',
      input_tokens: 5_000,
      cache_read_tokens: 45_000,
      output_tokens: 300,
    },
    // Step 11: prefix/tool change (same model, 5s gap, context not shrunk) -> prefix_changed
    {
      step_index: 11,
      type: 'PLANNER_RESPONSE',
      model: 'claude-opus-5-5-high',
      created_at: '2026-12-10T07:55:50Z',
      input_tokens: 52_000,
      cache_read_tokens: 2_000,
      output_tokens: 300,
    },
  ]);

  const report = analyzeTranscriptText(jsonl, VALID_UUID, TEST_CONFIG);

  assert.equal(report.steps[0].cache_miss, false);
  assert.equal(report.steps[2].cache_miss, true);
  assert.equal(report.steps[2].cache_miss_cause, 'idle_timeout');
  assert.equal(report.steps[2].idle_gap_seconds, 6900);
  assert.match(report.steps[2].cache_miss_label, /1h55p/);

  assert.equal(report.steps[7].model_switched, true);
  assert.equal(report.steps[7].cache_miss, true);
  assert.equal(report.steps[7].cache_miss_cause, 'model_switch');
  assert.match(report.steps[7].cache_miss_label, /gemini-4-neon-high.*claude-opus-5-5-high/);

  assert.equal(report.steps[8].cache_miss, true);
  assert.equal(report.steps[8].cache_miss_cause, 'context_reset');

  assert.equal(report.steps[10].cache_miss, true);
  assert.equal(report.steps[10].cache_miss_cause, 'prefix_changed');

  assert.equal(report.cache_miss_count, 4);
  assert.equal(report.model_switch_count, 1);
  assert.equal(report.tokens_reloaded_by_miss, 64_800 + 80_000 + 40_000 + 52_000);
  assert.equal(report.totals.cache_miss_count, 4);
  assert.equal(report.totals.tokens_reloaded_by_miss, 236_800);
  assert.equal(report.totals.model_switch_count, 1);
  assert.deepEqual(
    report.cache_miss_events.map((e) => e.cause),
    ['idle_timeout', 'model_switch', 'context_reset', 'prefix_changed'],
  );

  // check_health summary exposes the same Cache Hygiene metrics
  const summary = buildHealthSummary(report);
  assert.equal(summary.cache_miss_count, 4);
  assert.equal(summary.tokens_reloaded_by_miss, 236_800);
  assert.equal(summary.model_switch_count, 1);
  assert.equal(summary.cache_miss_events.length, 4);
  assert.deepEqual(summary.models, ['gemini-4-neon-high', 'claude-opus-5-5-high']);

  // Edge case: missing or reversed timestamps must never produce negative/NaN idle_gap_seconds
  const badTsReport = analyzeTranscriptText(
    makeJsonl([
      { step_index: 1, type: 'PLANNER_RESPONSE', model: 'gemini-4-neon-high', created_at: '2026-12-10T08:00:00Z', input_tokens: 40_000, cache_read_tokens: 0, output_tokens: 200 },
      { step_index: 2, type: 'PLANNER_RESPONSE', model: 'gemini-4-neon-high', created_at: '2026-12-10T07:00:00Z', input_tokens: 45_000, cache_read_tokens: 0, output_tokens: 200 },
      { step_index: 3, type: 'PLANNER_RESPONSE', model: 'gemini-4-neon-high', created_at: null, input_tokens: 50_000, cache_read_tokens: 0, output_tokens: 200 },
    ]),
    VALID_UUID,
    TEST_CONFIG,
  );
  assert.equal(badTsReport.steps[1].idle_gap_seconds, 0);
  assert.equal(badTsReport.steps[2].idle_gap_seconds, 0);
  assert.equal(badTsReport.steps[1].cache_miss_cause, 'prefix_changed');

  // Precedence ties: model_switch > context_reset > idle_timeout > prefix_changed
  const tieReport = analyzeTranscriptText(
    makeJsonl([
      { step_index: 1, type: 'PLANNER_RESPONSE', model: 'gemini-4-neon-high', created_at: '2026-12-10T06:00:00Z', input_tokens: 120_000, cache_read_tokens: 0, output_tokens: 200 },
      // Simultaneous model_switch + context_reset (< 65%) + idle_timeout (>= 300s) -> model_switch wins
      { step_index: 2, type: 'PLANNER_RESPONSE', model: 'claude-opus-5-5-high', created_at: '2026-12-10T06:30:00Z', input_tokens: 50_000, cache_read_tokens: 0, output_tokens: 200 },
      // Warm growth back to 120K
      { step_index: 3, type: 'PLANNER_RESPONSE', model: 'claude-opus-5-5-high', created_at: '2026-12-10T06:30:10Z', input_tokens: 70_000, cache_read_tokens: 50_000, output_tokens: 200 },
      // Simultaneous context_reset (< 65%) + idle_timeout (>= 300s), same model -> context_reset wins
      { step_index: 4, type: 'PLANNER_RESPONSE', model: 'claude-opus-5-5-high', created_at: '2026-12-10T07:00:10Z', input_tokens: 45_000, cache_read_tokens: 0, output_tokens: 200 },
    ]),
    VALID_UUID,
    TEST_CONFIG,
  );
  assert.equal(tieReport.steps[1].cache_miss_cause, 'model_switch');
  assert.equal(tieReport.steps[3].cache_miss_cause, 'context_reset');
});

test('GC-08 (v1.0.2): Idle Indicator helper, live tick, Steps/Chart warning badges, and Warm-Cache Handoff tip', () => {
  const html = readFileSync(new URL('../sidecars/pulse/index.html', import.meta.url), 'utf8');

  const idleFnMatch = html.match(/function computeIdleState\(lastStepTsSec, activeModel, currentContext, nowMs = Date\.now\(\)\) \{([\s\S]*?)\r?\n      \}/);
  assert.ok(idleFnMatch, 'index.html must define computeIdleState()');
  const computeIdleState = new Function(
    'lastStepTsSec',
    'activeModel',
    'currentContext',
    'nowMs = Date.now()',
    idleFnMatch[1],
  );

  const baseSec = 1_700_000_000;
  // < 60s -> hidden (empty label), no warn
  const fresh = computeIdleState(baseSec, 'claude-opus-5-5-high', 150_000, (baseSec + 40) * 1000);
  assert.equal(fresh.label, '');
  assert.equal(fresh.warn, false);

  // Heavy Claude session idle 6m -> warns
  const claudeWarn = computeIdleState(baseSec, 'claude-opus-5-5-high', 120_000, (baseSec + 360) * 1000);
  assert.equal(claudeWarn.label, 'Nghỉ: 6p');
  assert.equal(claudeWarn.warn, true);
  assert.match(claudeWarn.hint, /mở phiên mới/i);

  // Heavy Gemini session idle 8m -> label only, no warn (< 10m)
  const geminiOk = computeIdleState(baseSec, 'gemini-4-neon-high', 120_000, (baseSec + 480) * 1000);
  assert.equal(geminiOk.label, 'Nghỉ: 8p');
  assert.equal(geminiOk.warn, false);

  // Heavy Gemini session idle 13m -> warns (>= 10m empirically validated on live transcript)
  const geminiWarn = computeIdleState(baseSec, 'gemini-4-neon-high', 120_000, (baseSec + 780) * 1000);
  assert.equal(geminiWarn.label, 'Nghỉ: 13p');
  assert.equal(geminiWarn.warn, true);

  // Light session (40K) idle 115m -> label 1h55p, no false alarm
  const lightIdle = computeIdleState(baseSec, 'gemini-4-neon-high', 40_000, (baseSec + 6900) * 1000);
  assert.equal(lightIdle.label, 'Nghỉ: 1h55p');
  assert.equal(lightIdle.warn, false);

  // Invalid timestamp -> safe empty state
  const badTs = computeIdleState(0, 'gemini-4-neon-high', 200_000, (baseSec + 5000) * 1000);
  assert.equal(badTs.label, '');
  assert.equal(badTs.warn, false);

  // Live tick updates Idle Indicator even when transcript is unchanged
  assert.match(html, /function updateIdleIndicator\(/);
  assert.match(html, /setInterval\([\s\S]*?updateIdleIndicator\(\)/);

  // Steps & Chart warning badges + Cache Hygiene chips
  assert.match(html, /⚠ Mất cache/);
  assert.match(html, /⚠ Đổi model/);
  assert.match(html, /Gãy cache:/);

  // Warm-cache Handoff tip in both analyzer.mjs and index.html
  const analyzerSrc = readFileSync(new URL('../sidecars/pulse/analyzer.mjs', import.meta.url), 'utf8');
  assert.match(analyzerSrc, /cache còn nóng/i);
  assert.match(html, /cache còn nóng/i);
});

test('GC-09 (v1.0.2 -> v3.0): Safe File Handoff preset avoids blind overwrite and SKILL.md guards IDE/VS Code pill', () => {
  const html = readFileSync(new URL('../sidecars/pulse/index.html', import.meta.url), 'utf8');
  assert.match(html, /function buildHandoffPrompt\(/);

  const skillMd = readFileSync(new URL('../skills/session-health/SKILL.md', import.meta.url), 'utf8');
  assert.match(skillMd, /cache_miss_count/);
  assert.match(skillMd, /model_switch_count/);
  assert.match(skillMd, /IDE.*VS Code|VS Code.*IDE/i);
  assert.match(skillMd, /do not include|omit|must not/i);
});

test('v1.2 UI (GC-UI-01..05 & FM-UI-01..04): Compact/Detail toggle, DOM runtime harness, localStorage fallback, live tick, and XSS escaping', async () => {
  const html = readFileSync(new URL('../sidecars/pulse/index.html', import.meta.url), 'utf8');

  // 1. Extract and unit-test pure helpers directly
  const extractFn = (name) => {
    const startIdx = html.indexOf(`function ${name}(`);
    assert.notEqual(startIdx, -1, `index.html must define ${name}()`);
    const braceStart = html.indexOf('{', startIdx);
    let depth = 0;
    for (let i = braceStart; i < html.length; i++) {
      if (html[i] === '{') depth += 1;
      else if (html[i] === '}') {
        depth -= 1;
        if (depth === 0) return html.slice(startIdx, i + 1);
      }
    }
    throw new Error(`Unbalanced braces for ${name}()`);
  };

  const normalizeViewMode = new Function(`return (${extractFn('normalizeViewMode')})`)();
  assert.equal(normalizeViewMode('compact'), 'compact');
  assert.equal(normalizeViewMode('detail'), 'detail');
  assert.equal(normalizeViewMode(undefined), 'compact');
  assert.equal(normalizeViewMode('invalid-mode'), 'compact');

  const buildCompactModel = new Function(
    'data',
    'zoneInfo',
    'idleInfo',
    `${extractFn('fmtTok')}\n${extractFn('optStateTone')}\n${extractFn('pctOfWin')}\n${extractFn('fmtPctUsed')}\n${extractFn('buildCompactModel')}\nreturn buildCompactModel(data, zoneInfo, idleInfo);`,
  );

  // FM-UI-01: Empty session & compacted session (base > curr) never produce NaN or > 100% bar
  const emptyModel = buildCompactModel(
    { context_window: 1_000_000, ctx_window_pct: 0, totals: {}, optimum: {}, turns: [], steps: [] },
    { zone: 'green', label: 'Ngữ cảnh nhẹ', advice: 'OK', effWarn: 150_000, effCrit: 300_000 },
    { label: '', warn: false, hint: '' },
  );
  assert.equal(emptyModel.bar.basePct, 0);
  assert.equal(emptyModel.bar.growthPct, 0);
  assert.equal(emptyModel.bar.freePct, 100);
  assert.equal(emptyModel.topTurns.length, 0);

  const compactedModel = buildCompactModel(
    {
      context_window: 200_000,
      ctx_window_pct: 15,
      totals: { base_context: 100_000, current_context: 30_000, session_growth: -70_000, cache_hit_pct: 0 },
      optimum: { score: 80, state: 'ok', label: 'Ổn định' },
      turns: [],
      steps: [],
    },
    { zone: 'green', label: 'Ngữ cảnh nhẹ', advice: 'OK', effWarn: 150_000, effCrit: 180_000 },
    { label: '', warn: false, hint: '' },
  );
  assert.equal(compactedModel.bar.basePct + compactedModel.bar.growthPct + compactedModel.bar.freePct, 100);
  assert.equal(compactedModel.bar.growthPct, 0);

  // Turn context impact uses net/positive delta_context from steps instead of confusing 5.19M cumulative tool-step sum
  const deltaModel = buildCompactModel(
    {
      context_window: 1_000_000,
      ctx_window_pct: 25,
      totals: { base_context: 22_700, current_context: 250_800, session_growth: 228_100, cache_hit_pct: 84.9 },
      optimum: { score: 48, state: 'near', label: 'Sắp tới hạn', recent_cache_pct: 85 },
      steps: [
        { step_index: 1, turn_index: 1, has_usage: true, delta_context: 22_700 },
        { step_index: 2, turn_index: 2, has_usage: true, delta_context: 40_000 },
        { step_index: 3, turn_index: 6, has_usage: true, delta_context: 55_000 },
        { step_index: 4, turn_index: 6, has_usage: true, delta_context: 55_500 },
      ],
      turns: [
        { turn_index: 1, step_count: 1, total_tokens: 23_000, uncached_input_tokens: 22_700, output_tokens: 300, text: 'First turn' },
        { turn_index: 2, step_count: 1, total_tokens: 60_000, uncached_input_tokens: 40_000, output_tokens: 400, text: 'Second turn' },
        { turn_index: 6, step_count: 25, total_tokens: 5_190_000, uncached_input_tokens: 110_000, output_tokens: 5_000, text: 'Multi-tool turn' },
      ],
    },
    { zone: 'yellow', label: 'Ngữ cảnh cao', advice: 'Theo dõi', effWarn: 150_000, effCrit: 300_000 },
    { label: 'Nghỉ: 9p', warn: false, hint: '' },
  );
  assert.equal(deltaModel.topTurns[0].turn_index, 6);
  assert.equal(deltaModel.topTurns[0].context_delta, 110_500);
  assert.equal(deltaModel.topTurns[0].cum_tokens, 5_190_000);
  assert.equal(deltaModel.topTurns[0].step_count, 25);

  // M3: Turn with 0 context_delta (e.g. post-/compact shrink) must not appear in Top 3 context-growth turns
  const postCompactTurnModel = buildCompactModel(
    {
      context_window: 1_000_000,
      ctx_window_pct: 6,
      totals: { base_context: 100_000, current_context: 60_000, session_growth: -40_000, cache_hit_pct: 0 },
      optimum: { score: 90, state: 'ok', label: 'Ổn định' },
      steps: [
        { step_index: 1, turn_index: 1, has_usage: true, delta_context: 100_000 },
        { step_index: 2, turn_index: 2, has_usage: true, delta_context: -40_000 },
      ],
      turns: [
        { turn_index: 1, step_count: 1, total_tokens: 100_400, uncached_input_tokens: 100_000, output_tokens: 400, text: 'Turn 1' },
        { turn_index: 2, step_count: 1, total_tokens: 60_300, uncached_input_tokens: 60_000, output_tokens: 300, text: 'Compact turn' },
      ],
    },
    { zone: 'green', label: 'Ngữ cảnh nhẹ', advice: 'OK', effWarn: 150_000, effCrit: 300_000 },
  );
  assert.equal(postCompactTurnModel.topTurns.length, 1);
  assert.equal(postCompactTurnModel.topTurns[0].turn_index, 1);
  assert.equal(postCompactTurnModel.breakdownRows[0].label, 'Sau /compact');

  // 2. Full DOM runtime harness executing the real inline <script> from index.html
  function createUiHarness({ initialStorage = {}, throwStorage = false, sessionPayload }) {
    const storageMap = new Map(Object.entries(initialStorage));
    const elements = new Map();
    const intervals = [];
    const clipboardCalls = [];
    let currentPayload = sessionPayload;

    function makeClassList(el) {
      const set = new Set();
      return {
        add: (...cls) => cls.forEach((c) => set.add(c)),
        remove: (...cls) => cls.forEach((c) => set.delete(c)),
        toggle: (c, force) => {
          if (force === undefined) {
            if (set.has(c)) set.delete(c);
            else set.add(c);
          } else if (force) set.add(c);
          else set.delete(c);
        },
        contains: (c) => set.has(c),
      };
    }

    function makeEl(id = '', dataset = {}) {
      const attrs = new Map();
      const listeners = new Map();
      let _innerHTML = '';
      const el = {
        id,
        dataset: { ...dataset },
        style: {
          props: new Map(),
          setProperty(k, v) { this.props.set(k, String(v)); },
          removeProperty(k) { this.props.delete(k); },
        },
        hidden: false,
        disabled: false,
        open: false,
        value: '',
        textContent: '',
        title: '',
        scrollTop: 0,
        children: [],
        className: '',
        setAttribute(k, v) { attrs.set(k, String(v)); },
        getAttribute(k) { return attrs.get(k) ?? null; },
        addEventListener(type, fn) {
          if (!listeners.has(type)) listeners.set(type, []);
          listeners.get(type).push(fn);
        },
        dispatchClick(targetEl = el) {
          for (const fn of listeners.get('click') || []) {
            fn({ target: targetEl });
          }
        },
        querySelectorAll(sel) {
          const m = sel.match(/\[([^\]=]+)\]/);
          if (m) return el.children.filter((c) => Object.hasOwn(c.dataset, 'viewMode') || c.className.includes('seg-btn'));
          const cls = sel.startsWith('.') ? sel.slice(1) : sel;
          return el.children.filter((c) => c.className.split(/\s+/).includes(cls));
        },
        closest(sel) {
          if (sel === '[data-view-mode]' && el.dataset.viewMode) return el;
          if (sel === '.seg-btn' && (el.className.includes('seg-btn') || el.dataset.themeMode)) return el;
          if (sel === '.tab-btn' && el.dataset.tab) return el;
          if (sel === '.preset-dot' && el.dataset.preset) return el;
          return null;
        },
        focus() {},
        select() {},
        scrollIntoView() {},
        contains() { return false; },
      };
      el.classList = makeClassList(el);
      Object.defineProperty(el, 'innerHTML', {
        get() { return _innerHTML; },
        set(v) {
          _innerHTML = String(v ?? '');
          for (const m of _innerHTML.matchAll(/\bid="([A-Za-z0-9_-]+)"/g)) {
            if (!elements.has(m[1])) elements.set(m[1], makeEl(m[1]));
          }
        },
      });
      if (id) elements.set(id, el);
      return el;
    }

    const ids = [
      'liveDot', 'viewModeBar', 'modelBadge', 'btnRefresh', 'stateBanner', 'appView',
      'compactView', 'compactHeader', 'compactMetaBar', 'compactIdleBadge', 'compactBar', 'compactCols',
      'compactIdleHint', 'compactFooterHint', 'btnCopyHandoffCompact', 'btnGoDetail',
      'detailView', 'statusHeader', 'statusRing', 'statusHeroInfo', 'statusBody',
      'btnCopyHandoff', 'copyFeedback', 'copyFallbackBox', 'accDetails', 'trendBadge',
      'chartSvgHost', 'chartTip', 'tabsBar', 'tabPanel', 'settingsMeta',
      'inpPerfWarn', 'inpPerfCrit', 'btnApplyThresholds', 'btnResetThresholds',
      'settingsMsg', 'themeModeBar', 'accentPresetBar', 'inpAccentColor',
      'inpColorCache', 'inpColorNew', 'inpColorOut', 'btnResetAppearance',
    ];
    for (const id of ids) makeEl(id);

    const compactBtn = makeEl('', { viewMode: 'compact' });
    compactBtn.className = 'seg-btn';
    const detailBtn = makeEl('', { viewMode: 'detail' });
    detailBtn.className = 'seg-btn';
    elements.get('viewModeBar').children = [compactBtn, detailBtn];

    const themeDarkBtn = makeEl('', { themeMode: 'dark' });
    themeDarkBtn.className = 'seg-btn';
    const themeAutoBtn = makeEl('', { themeMode: 'auto' });
    themeAutoBtn.className = 'seg-btn';
    elements.get('themeModeBar').children = [themeAutoBtn, themeDarkBtn];

    const rootEl = makeEl('html');
    const bodyEl = makeEl('body');
    const doc = {
      hidden: false,
      activeElement: null,
      documentElement: rootEl,
      body: bodyEl,
      head: makeEl('head'),
      getElementById: (id) => elements.get(id) || null,
      createElement: () => makeEl(),
    };

    const localStorageMock = {
      getItem(k) {
        if (throwStorage) throw new Error('Storage blocked');
        return storageMap.has(k) ? storageMap.get(k) : null;
      },
      setItem(k, v) {
        if (throwStorage) throw new Error('Storage blocked');
        storageMap.set(k, String(v));
      },
      removeItem(k) {
        if (throwStorage) throw new Error('Storage blocked');
        storageMap.delete(k);
      },
    };

    const scriptBody = html.match(/<script>([\s\S]*?)<\/script>/i)[1];
    const sandbox = {
      window: {
        sidecar: {
          conversationId: VALID_UUID,
          async fetch() {
            return { ok: true, async json() { return currentPayload; } };
          },
        },
        matchMedia: () => ({ matches: false, addEventListener() {} }),
      },
      document: doc,
      location: { search: '' },
      localStorage: localStorageMock,
      navigator: {
        clipboard: {
          async writeText(txt) { clipboardCalls.push(txt); },
        },
      },
      getComputedStyle: () => ({ getPropertyValue: () => '', backgroundColor: '' }),
      setInterval: (fn, ms) => { intervals.push({ fn, ms }); return intervals.length; },
      setTimeout: (fn) => { return { fn }; },
      clearTimeout: () => {},
      URLSearchParams,
      Date,
      Math,
      Number,
      String,
      Boolean,
      Array,
      Set,
      Object,
      JSON,
    };
    sandbox.globalThis = sandbox;
    vm.runInNewContext(scriptBody, sandbox);

    return {
      elements,
      storageMap,
      intervals,
      clipboardCalls,
      rootEl,
      compactBtn,
      detailBtn,
      themeDarkBtn,
      setPayload(next) { currentPayload = next; },
    };
  }

  const nowSec = Math.floor(Date.now() / 1000);
  const samplePayload = {
    ok: true,
    session_id: VALID_UUID,
    title: 'UI Runtime Check',
    title_source: 'api',
    primary_model: 'gemini-4-hydrogen-high',
    last_model: 'gemini-4-hydrogen-high',
    models: [{ model: 'gemini-4-hydrogen-high' }],
    context_window: 1_000_000,
    ctx_window_pct: 25,
    perf_warn: 150_000,
    perf_crit: 300_000,
    config_perf_warn: 150_000,
    config_perf_crit: 300_000,
    user_turn_count: 4,
    model_step_count: 10,
    tool_call_count: 6,
    error_count: 0,
    cache_miss_count: 0,
    tokens_reloaded_by_miss: 0,
    model_switch_count: 0,
    cache_miss_events: [],
    last_step_timestamp: nowSec - 720, // 12m idle
    totals: {
      base_context: 50_000,
      current_context: 250_000,
      session_growth: 200_000,
      cache_hit_pct: 90,
      tokens_saved_by_cache: 450_000,
    },
    optimum: { score: 85, state: 'ok', label: 'Tối ưu', reason: 'Ngữ cảnh cao, cache ổn định' },
    token_trend: { trend_label: 'Tăng đều', mean_tokens: 25_000 },
    steps: [
      { step_index: 1, turn_index: 1, has_usage: true, delta_context: 50_000 },
      { step_index: 2, turn_index: 2, has_usage: true, delta_context: 120_000 },
      { step_index: 3, turn_index: 3, has_usage: true, delta_context: 60_000 },
      { step_index: 4, turn_index: 4, has_usage: true, delta_context: 20_000 },
    ],
    turns: [
      { turn_index: 1, step_index: 1, step_count: 1, total_tokens: 60_000, uncached_input_tokens: 50_000, output_tokens: 500, text: 'Turn one' },
      { turn_index: 2, step_index: 2, step_count: 15, total_tokens: 5_190_000, uncached_input_tokens: 120_000, output_tokens: 2_000, text: 'Heavy turn two' },
      { turn_index: 3, step_index: 3, step_count: 1, total_tokens: 120_000, uncached_input_tokens: 60_000, output_tokens: 500, text: 'Turn three' },
      { turn_index: 4, step_index: 4, step_count: 1, total_tokens: 40_000, uncached_input_tokens: 20_000, output_tokens: 300, text: 'Turn four' },
    ],
    tools: [],
  };

  // GC-UI-01 & GC-UI-02: Default compact, breakdown rows, deduplicated Sức khỏe chip, view switch + persistence
  const h1 = createUiHarness({ sessionPayload: samplePayload });
  await new Promise((r) => setTimeout(r, 15));

  assert.equal(h1.elements.get('compactView').hidden, false);
  assert.equal(h1.elements.get('detailView').hidden, true);
  assert.equal(h1.compactBtn.getAttribute('aria-pressed'), 'true');
  assert.equal(h1.detailBtn.getAttribute('aria-pressed'), 'false');

  assert.match(h1.elements.get('compactMetaBar').innerHTML, /4 lượt · 10 bước · 6 tools/);
  const compactBarHtml = h1.elements.get('compactBar').innerHTML;
  assert.match(compactBarHtml, /250\.0K[\s\S]*?1\.00M[\s\S]*?\(25%\)/);
  assert.match(compactBarHtml, /Cache\s*90%[\s\S]*?Khỏe\s*85\/100/);
  assert.doesNotMatch(compactBarHtml, /ctx-bar-legend/, 'Round 3 compact bar must omit redundant bottom legend');

  const compactColsHtml = h1.elements.get('compactCols').innerHTML;
  assert.doesNotMatch(compactColsHtml, /Trạng thái phiên|compact-col-left[\s\S]*?stat-row/, 'Round 3 compact view must remove 4-row Trạng thái phiên column');
  assert.match(compactColsHtml, /<th>Hạng mục<\/th>[\s\S]*?<th class="num">Tokens<\/th>[\s\S]*?<th class="pct">%<\/th>/);
  assert.match(compactColsHtml, /Nền Step 1[\s\S]*?50\.0K[\s\S]*?5%/);
  assert.match(compactColsHtml, /Phát sinh[\s\S]*?\+200\.0K[\s\S]*?20%/);
  assert.match(compactColsHtml, /Còn trống[\s\S]*?750\.0K[\s\S]*?75%/);
  assert.match(compactColsHtml, /#2[\s\S]*?Heavy turn two[\s\S]*?\+120\.0K/);
  assert.doesNotMatch(compactColsHtml, />5\.19M</, 'Top turns must display context growth delta instead of cumulative 5.19M');

  // Round 3 ultra-compact 1-line footer cue (no multi-line prose)
  assert.equal(h1.elements.get('compactFooterHint').textContent, 'Sắp tới hạn');
  assert.match(h1.elements.get('compactFooterHint').title, /Ngữ cảnh/);

  // Detail view has Sức khỏe: 85/100 only once (in statusHeroInfo, not duplicated in statusBody .diag-chips)
  assert.match(h1.elements.get('statusHeroInfo').innerHTML, /Sức khỏe:\s*85\/100/);
  assert.doesNotMatch(h1.elements.get('statusBody').innerHTML, /Sức khỏe:/);

  // Click Detail toggle -> persists 'detail' and switches views
  h1.elements.get('viewModeBar').dispatchClick(h1.detailBtn);
  assert.equal(h1.elements.get('compactView').hidden, true);
  assert.equal(h1.elements.get('detailView').hidden, false);
  assert.equal(h1.storageMap.get('sessionPulse.viewMode.v1'), 'detail');

  // Reload with saved 'detail' -> restores Detail view
  const hReload = createUiHarness({
    initialStorage: { 'sessionPulse.viewMode.v1': 'detail' },
    sessionPayload: samplePayload,
  });
  await new Promise((r) => setTimeout(r, 15));
  assert.equal(hReload.elements.get('compactView').hidden, true);
  assert.equal(hReload.elements.get('detailView').hidden, false);

  // FM-UI-02: Blocked or corrupted localStorage falls back safely to 'compact'
  const hGarbage = createUiHarness({
    initialStorage: { 'sessionPulse.viewMode.v1': 'hacked' },
    sessionPayload: samplePayload,
  });
  await new Promise((r) => setTimeout(r, 15));
  assert.equal(hGarbage.elements.get('compactView').hidden, false);
  assert.equal(hGarbage.elements.get('detailView').hidden, true);

  const hBlocked = createUiHarness({ throwStorage: true, sessionPayload: samplePayload });
  await new Promise((r) => setTimeout(r, 15));
  assert.equal(hBlocked.elements.get('compactView').hidden, false);

  // GC-UI-03 & FM-UI-03: Live tick 3s updates idle badge & hint in BOTH views, Copy Handoff works in Compact view
  const warnPayload = {
    ...samplePayload,
    cache_miss_count: 2,
    tokens_reloaded_by_miss: 160_000,
    model_switch_count: 1,
    cache_miss_events: [{ step_index: 3, label: 'Nghỉ 12p', reloaded_tokens: 160_000 }],
    totals: { ...samplePayload.totals, current_context: 150_000, session_growth: 100_000, cache_hit_pct: 45 },
  };
  const hWarn = createUiHarness({ sessionPayload: warnPayload });
  await new Promise((r) => setTimeout(r, 15));

  assert.equal(hWarn.intervals.length, 1);
  assert.equal(hWarn.intervals[0].ms, 3000);
  hWarn.intervals[0].fn(); // Trigger 3s tick manually
  assert.equal(hWarn.elements.get('compactIdleBadge').textContent, 'Nghỉ: 12p');
  assert.match(hWarn.elements.get('compactIdleBadge').className, /yellow/);
  assert.equal(hWarn.elements.get('compactIdleBadge').hidden, false);
  assert.equal(hWarn.elements.get('compactIdleHint').hidden, false);
  assert.equal(hWarn.elements.get('idleBadge').textContent, 'Nghỉ: 12p');
  assert.equal(hWarn.elements.get('idleHint').hidden, false);
  assert.match(hWarn.elements.get('compactCols').innerHTML, /Gãy cache[\s\S]*?2 lần[\s\S]*?160\.0K/);
  assert.match(hWarn.elements.get('compactCols').innerHTML, /Đổi model[\s\S]*?1 lần/);

  hWarn.elements.get('btnCopyHandoffCompact').dispatchClick();
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(hWarn.clipboardCalls.length, 1);
  assert.ok(hWarn.clipboardCalls[0].length > 20, 'Copy Handoff must copy non-empty prompt');
  assert.equal(hWarn.elements.get('btnCopyHandoffCompact').textContent, '✓ Đã copy!');

  // #btnGoDetail switches to Detail and opens #accDetails, and Detail #btnCopyHandoff works too
  hWarn.elements.get('btnGoDetail').dispatchClick();
  assert.equal(hWarn.elements.get('detailView').hidden, false);
  assert.equal(hWarn.elements.get('accDetails').open, true);
  hWarn.elements.get('btnCopyHandoff').dispatchClick();
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(hWarn.clipboardCalls.length, 2);

  // GC-UI-05: Theme dark mode & custom threshold perfCrit transition (Ngữ cảnh cao -> Ngữ cảnh quá tải) sync to both views
  h1.elements.get('themeModeBar').dispatchClick(h1.themeDarkBtn);
  assert.equal(h1.rootEl.dataset.pulseTone, 'dark');
  assert.match(h1.elements.get('compactMetaBar').innerHTML, /Ngữ cảnh cao/);
  h1.elements.get('inpPerfWarn').value = '100000';
  h1.elements.get('inpPerfCrit').value = '200000';
  h1.elements.get('btnApplyThresholds').dispatchClick();
  assert.match(h1.elements.get('compactMetaBar').innerHTML, /Ngữ cảnh quá tải/);
  assert.match(h1.elements.get('compactBar').innerHTML, /Cảnh báo 100\.0K · Quá tải 200\.0K/);
  assert.equal(h1.elements.get('compactFooterHint').textContent, 'Mở phiên mới');
  assert.match(h1.elements.get('statusHeroInfo').innerHTML, /Ngữ cảnh quá tải/);
  assert.match(h1.elements.get('statusBody').innerHTML, /Quá tải ≥ 200\.0K/);

  // FM-UI-V3-01: Empty session renders Cache — · Khỏe 100/100 cleanly without NaN
  const emptyHarness = createUiHarness({
    sessionPayload: {
      ok: true,
      session_id: VALID_UUID,
      title: 'Empty Check',
      title_source: 'prompt',
      primary_model: 'gemini-4-hydrogen-high',
      last_model: 'gemini-4-hydrogen-high',
      models: [],
      context_window: 1_000_000,
      ctx_window_pct: 0,
      perf_warn: 150_000,
      perf_crit: 300_000,
      user_turn_count: 0,
      model_step_count: 0,
      tool_call_count: 0,
      error_count: 0,
      totals: { base_context: 0, current_context: 0, session_growth: 0, cache_hit_pct: 0, tokens_saved_by_cache: 0 },
      optimum: { score: 100, state: 'wait', label: 'Mới bắt đầu', reason: '' },
      token_trend: {},
      steps: [],
      turns: [],
      tools: [],
    },
  });
  await new Promise((r) => setTimeout(r, 15));
  assert.match(emptyHarness.elements.get('compactBar').innerHTML, /Cache\s*—[\s\S]*?Khỏe\s*100\/100/);
  assert.equal(emptyHarness.elements.get('compactFooterHint').textContent, 'Còn thoáng');

  // FM-UI-04: XSS payloads in title, turns, optimum reason/label are escaped cleanly
  const xssPayload = {
    ...samplePayload,
    title: '<script>alert(1)</script>',
    primary_model: '<img src=x onerror=alert(3)>',
    last_model: '<img src=x onerror=alert(3)>',
    models: [{ model: '<img src=x onerror=alert(3)>' }],
    optimum: { score: 70, state: 'near', label: '"><img src=x onerror=alert(2)>', reason: '<b>bad</b>' },
    turns: [{ turn_index: 1, step_index: 1, total_tokens: 50_000, text: '<script>evil()</script>' }],
  };
  const hXss = createUiHarness({ sessionPayload: xssPayload });
  await new Promise((r) => setTimeout(r, 15));
  for (const id of ['compactHeader', 'compactMetaBar', 'compactBar', 'compactCols', 'statusHeader', 'statusHeroInfo', 'statusBody']) {
    const rendered = hXss.elements.get(id).innerHTML;
    assert.doesNotMatch(rendered, /<script\b|<img\b|<b>/i, `FM-UI-04: unescaped HTML leaked in #${id}`);
  }
  assert.match(hXss.elements.get('compactHeader').innerHTML, /&lt;script&gt;alert\(1\)&lt;\/script&gt;/);

  // I1: .ctx-bar-head keeps proportional stats at 11.5px (without mono) so 340px panel stays on 1 row
  assert.match(html, /\.ctx-bar-head\s*\{[\s\S]*?font-size:\s*11\.5px/);
  assert.match(html, /\.ctx-bar-stats\s*\{[\s\S]*?font-variant-numeric:\s*tabular-nums/);
  assert.doesNotMatch(html, /class="ctx-bar-stats mono"/);

  // GC-UI-04 & V3.1 1-column flat layout contracts: single-column Context usage table + bottom Top 3, [hidden] overrides .pill inline-flex, Detail .detail-model-row nowrap
  assert.match(html, /overflow-x:\s*hidden/);
  assert.match(html, /\[hidden\]\s*\{\s*display:\s*none\s*!important;\s*\}/);
  assert.match(html, /@media\s*\(max-width:\s*380px\)/);
  assert.match(html, /@media\s*\(max-width:\s*319px\)\s*\{[\s\S]*?\.compact-footer\s+\.link-btn\s*\{[\s\S]*?margin-left:\s*auto/);
  assert.match(html, /\.detail-model-row\s*\{[\s\S]*?flex-wrap:\s*nowrap/);
  assert.match(html, /\.compact-cols\s*\{[\s\S]*?flex-direction:\s*column/);
  assert.match(html, /\.compact-col-right\s*\{[\s\S]*?border-top:\s*1px solid var\(--border\)/);
  assert.match(html, /\.model-pill\s*\{[\s\S]*?text-overflow:\s*ellipsis/);
  assert.match(html, /class="detail-model-row"[\s\S]*?id="modelBadge"[\s\S]*?class="hero-action"[\s\S]*?id="btnCopyHandoff"[\s\S]*?class="hero"/);
  assert.doesNotMatch(html, /id="compactFooterAdvice"|class="compact-footer-left"|Chi tiết:\s*<\/div>\s*<div class="stat-row">/, 'Round 3 removes verbose compact footer prose');
  assert.match(html, /id="btnGoDetail"[^>]*>Chi tiết →<\/button>/);
});

test('GC-H01..H05 & FM-H01..H05 (v2.1): Read-only multi-session history scanner, averages, caching, edge cases, and security guards', async () => {
  const { mkdirSync, utimesSync } = await import('node:fs');

  // FM-H04: limit clamping [1..10], default 8
  assert.equal(clampHistoryLimit(undefined), 8);
  assert.equal(clampHistoryLimit('abc'), 8);
  assert.equal(clampHistoryLimit(0), 8);
  assert.equal(clampHistoryLimit(-5), 8);
  assert.equal(clampHistoryLimit(5), 5);
  assert.equal(clampHistoryLimit(10), 10);
  assert.equal(clampHistoryLimit(9999), 10);

  // FM-H01: Missing or empty brain directory returns empty list without crashing
  const missingRes = await scanRecentSessions(
    [{ name: 'antigravity', dir: join(tmpdir(), 'pulse-nonexistent-brain-dir-99999') }],
    { limit: 5, config: TEST_CONFIG },
  );
  assert.equal(missingRes.ok, true);
  assert.deepEqual(missingRes.sessions, []);
  assert.equal(missingRes.summary.count, 0);
  assert.equal(missingRes.summary.prev_avg_base_context, null);
  assert.equal(missingRes.summary.base_delta_pct, null);

  // Build temp multi-source brain dir with 12 valid sessions + junk dirs + 0-byte file + duplicate UUID + 0-token session
  const root = mkdtempSync(join(tmpdir(), 'pulse-history-'));
  try {
    const brainA = join(root, 'antigravity', 'brain');
    const brainB = join(root, 'antigravity-cli', 'brain');
    mkdirSync(brainA, { recursive: true });
    mkdirSync(brainB, { recursive: true });

    const makeUuid = (n) => `11111111-2222-4333-8444-${String(n).padStart(12, '0')}`;
    const baseTimeSec = 1_760_000_000;

    // 12 valid sessions in brainA with increasing mtime (session 12 is newest)
    for (let i = 1; i <= 12; i++) {
      const id = makeUuid(i);
      const logDir = join(brainA, id, '.system_generated', 'logs');
      mkdirSync(logDir, { recursive: true });
      const filePath = join(logDir, 'transcript.jsonl');
      const baseTok = i === 12 ? 20_000 : i === 11 ? 30_000 : 20_000;
      const peakTok = i === 12 ? 320_000 : i === 11 ? 180_000 : 80_000;
      writeFileSync(
        filePath,
        makeJsonl([
          { step_index: 0, type: 'USER_INPUT', created_at: '2026-12-10T06:00:00Z', content: `Session #${i}` },
          {
            step_index: 1,
            type: 'PLANNER_RESPONSE',
            model: 'gemini-4-neon-high',
            created_at: '2026-12-10T06:00:02Z',
            input_tokens: baseTok,
            cache_read_tokens: 0,
            output_tokens: 500,
          },
          {
            step_index: 2,
            type: 'PLANNER_RESPONSE',
            model: 'gemini-4-neon-high',
            created_at: '2026-12-10T06:00:05Z',
            input_tokens: Math.max(0, peakTok - baseTok),
            cache_read_tokens: baseTok,
            output_tokens: 500,
          },
        ]),
        'utf8',
      );
      const mtime = baseTimeSec + i * 60;
      utimesSync(filePath, mtime, mtime);
    }

    // FM-H02: Junk directories & empty 0-byte transcript must be ignored silently
    mkdirSync(join(brainA, '.DS_Store'), { recursive: true });
    mkdirSync(join(brainA, 'not-a-uuid', '.system_generated', 'logs'), { recursive: true });
    writeFileSync(join(brainA, 'not-a-uuid', '.system_generated', 'logs', 'transcript.jsonl'), '{}\n', 'utf8');
    const emptyUuid = makeUuid(99);
    mkdirSync(join(brainA, emptyUuid, '.system_generated', 'logs'), { recursive: true });
    writeFileSync(join(brainA, emptyUuid, '.system_generated', 'logs', 'transcript.jsonl'), '', 'utf8');

    // FM-H06: Subagent transcript (no USER_INPUT -> user_turn_count = 0, low ~12K base) with newest mtime must be excluded
    const subagentUuid = makeUuid(98);
    const subagentDir = join(brainA, subagentUuid, '.system_generated', 'logs');
    mkdirSync(subagentDir, { recursive: true });
    const subagentPath = join(subagentDir, 'transcript.jsonl');
    writeFileSync(
      subagentPath,
      makeJsonl([
        {
          step_index: 1,
          type: 'PLANNER_RESPONSE',
          model: 'gemini-4-neon-high',
          created_at: '2026-12-10T06:00:02Z',
          input_tokens: 12_000,
          cache_read_tokens: 0,
          output_tokens: 400,
        },
      ]),
      'utf8',
    );
    const subagentMtime = baseTimeSec + 13 * 60; // newer than #12
    utimesSync(subagentPath, subagentMtime, subagentMtime);

    // FM-H05: Duplicate UUID in brainB with newer mtime overrides brainA
    const dupId = makeUuid(10);
    const dupDir = join(brainB, dupId, '.system_generated', 'logs');
    mkdirSync(dupDir, { recursive: true });
    const dupPath = join(dupDir, 'transcript.jsonl');
    writeFileSync(
      dupPath,
      makeJsonl([
        { step_index: 0, type: 'USER_INPUT', created_at: '2026-12-10T06:00:00Z', content: '<img src=x onerror=alert(1)>' },
        {
          step_index: 1,
          type: 'PLANNER_RESPONSE',
          model: 'gemini-4-neon-high',
          created_at: '2026-12-10T06:00:02Z',
          input_tokens: 20_000,
          cache_read_tokens: 0,
          output_tokens: 400,
        },
        {
          step_index: 2,
          type: 'PLANNER_RESPONSE',
          model: 'gemini-4-neon-high',
          created_at: '2026-12-10T06:00:05Z',
          input_tokens: 60_000,
          cache_read_tokens: 20_000,
          output_tokens: 400,
        },
      ]),
      'utf8',
    );
    const newerMtime = baseTimeSec + 11 * 60 + 30; // between #11 and #12
    utimesSync(dupPath, newerMtime, newerMtime);

    // GC-H01 & GC-H04: Track actual readReport calls — only top 5 files are read; second call hits cache
    const readIds = [];
    const memo = new Map();
    const cachedReader = async (cand) => {
      const key = `${cand.session_id}|${cand.mtime_ms}:${cand.size}`;
      if (memo.has(key)) return memo.get(key);
      readIds.push(cand.session_id);
      const rep = await analyzeTranscriptFile(cand.path, cand.session_id, TEST_CONFIG);
      memo.set(key, rep);
      return rep;
    };

    const sources = [
      { name: 'antigravity', dir: brainA },
      { name: 'antigravity-cli', dir: brainB },
    ];
    const currentId = makeUuid(12);
    const res1 = await scanRecentSessions(sources, {
      limit: 5,
      currentSessionId: currentId,
      config: TEST_CONFIG,
      readReport: cachedReader,
    });

    assert.equal(res1.ok, true);
    assert.equal(res1.limit, 5);
    assert.equal(res1.sessions.length, 5);
    assert.equal(readIds.length, 6, 'GC-H01 + FM-H06: Reads 1 skipped subagent + top 5 newest user sessions out of 13');

    // Order must be: #12 (newest), #10 (newer dup in brainB), #11, #9, #8
    assert.deepEqual(
      res1.sessions.map((s) => s.session_id),
      [makeUuid(12), makeUuid(10), makeUuid(11), makeUuid(9), makeUuid(8)],
    );

    // GC-H05: Current session flagged & perf_zone computed on peak_context
    assert.equal(res1.sessions[0].is_current, true);
    assert.equal(res1.sessions[0].perf_zone, 'red'); // peak 320K >= 300K
    assert.equal(res1.sessions[1].is_current, false);
    assert.equal(res1.sessions[1].perf_zone, 'green'); // peak 80K
    assert.equal(res1.sessions[2].perf_zone, 'yellow'); // #11 peak 180K >= 150K

    // GC-H04: Second call with unchanged mtimeMs:size performs 0 additional disk parses
    readIds.length = 0;
    const res2 = await scanRecentSessions(sources, {
      limit: 5,
      currentSessionId: currentId,
      config: TEST_CONFIG,
      readReport: cachedReader,
    });
    assert.equal(readIds.length, 0, 'GC-H04: Unchanged files must be served from cache');
    assert.deepEqual(res2.sessions, res1.sessions);

    // GC-H02: Exact average & base_delta_pct calculation
    const sum3 = summarizeSessionHistory(
      [
        { session_id: makeUuid(1), base_context: 20_000, peak_context: 90_000 },
        { session_id: makeUuid(2), base_context: 30_000, peak_context: 180_000 },
        { session_id: makeUuid(3), base_context: 20_000, peak_context: 120_000 },
      ],
      makeUuid(1),
    );
    assert.equal(sum3.summary.avg_base_context, 23_333);
    assert.equal(sum3.summary.avg_peak_context, 130_000);
    assert.equal(sum3.summary.prev_avg_base_context, 25_000);
    assert.equal(sum3.summary.prev_count, 2);
    closeTo(sum3.summary.base_delta_pct, -20.0, 0.05);

    // GC-H03: Single session -> prev_avg_base_context & base_delta_pct are null (no NaN / div-by-0)
    const sum1 = summarizeSessionHistory(
      [{ session_id: makeUuid(1), base_context: 24_000, peak_context: 50_000 }],
      makeUuid(1),
    );
    assert.equal(sum1.summary.prev_avg_base_context, null);
    assert.equal(sum1.summary.base_delta_pct, null);
    assert.equal(sum1.summary.avg_base_context, 24_000);

    // FM-H03: 0-token session excluded from average denominator
    const sumWithZero = summarizeSessionHistory(
      [
        { session_id: makeUuid(1), base_context: 20_000, peak_context: 100_000 },
        { session_id: makeUuid(2), base_context: 0, peak_context: 0 },
        { session_id: makeUuid(3), base_context: 40_000, peak_context: 200_000 },
      ],
      makeUuid(1),
    );
    assert.equal(sumWithZero.summary.count, 3);
    assert.equal(sumWithZero.summary.metered_count, 2);
    assert.equal(sumWithZero.summary.avg_base_context, 30_000);
    assert.equal(sumWithZero.summary.avg_peak_context, 150_000);
    assert.equal(sumWithZero.summary.prev_avg_base_context, 40_000);
    closeTo(sumWithZero.summary.base_delta_pct, -50.0, 0.05);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('v2.1 Backend & UI Contract: /api/history endpoint, lazy-load accordion in Detail view, 5|10 switch, and XSS escaping', async () => {
  const mainJs = readFileSync(new URL('../sidecars/pulse/main.mjs', import.meta.url), 'utf8');
  assert.match(mainJs, /app\.api\(\s*['"]\/api\/history['"]/);
  assert.match(mainJs, /scanRecentSessions/);
  assert.match(mainJs, /MAX_CACHE_SIZE\s*=\s*30/);

  const html = readFileSync(new URL('../sidecars/pulse/index.html', import.meta.url), 'utf8');
  assert.match(html, /id="accHistory"/);
  assert.match(html, /id="historyLimitBar"/);
  assert.match(html, /id="historySummary"/);
  assert.match(html, /id="historyList"/);
  assert.match(html, /\/api\/history/);
  assert.match(html, /data-history-limit="5"/);
  assert.match(html, /data-history-limit="10"/);
  assert.match(html, /accHistory\.addEventListener\(['"]toggle['"]/);

  // Runtime test of renderHistory() with XSS title & comparison summary (FM-H05 + GC-H02 + GC-H03)
  const extractFn = (name) => {
    const startIdx = html.indexOf(`function ${name}(`);
    assert.notEqual(startIdx, -1, `index.html must define ${name}()`);
    const braceStart = html.indexOf('{', startIdx);
    let depth = 0;
    for (let i = braceStart; i < html.length; i++) {
      if (html[i] === '{') depth += 1;
      else if (html[i] === '}') {
        depth -= 1;
        if (depth === 0) return html.slice(startIdx, i + 1);
      }
    }
    throw new Error(`Unbalanced braces for ${name}()`);
  };

  const escMatch = html.match(/const esc = [\s\S]*?\)\);/);
  assert.ok(escMatch, 'index.html must define const esc');
  const historySummaryEl = { innerHTML: '' };
  const historyListEl = { innerHTML: '' };
  const renderHistory = new Function(
    'historySummary',
    'historyList',
    `${escMatch[0]}\n${extractFn('fmtTok')}\n${extractFn('renderHistory')}\nreturn renderHistory;`,
  )(historySummaryEl, historyListEl);

  renderHistory({
    ok: true,
    sessions: [
      {
        session_id: VALID_UUID,
        title: '<img src=x onerror=alert(1)>',
        is_current: true,
        base_context: 20_000,
        peak_context: 320_000,
        cache_hit_pct: 88,
        cache_miss_count: 1,
        perf_zone: 'red',
      },
      {
        session_id: '22222222-3333-4444-8555-666666666666',
        title: 'Previous session',
        is_current: false,
        base_context: 25_000,
        peak_context: 120_000,
        cache_hit_pct: 92,
        cache_miss_count: 0,
        perf_zone: 'green',
      },
    ],
    summary: {
      count: 2,
      metered_count: 2,
      avg_base_context: 22_500,
      avg_peak_context: 220_000,
      prev_count: 1,
      prev_avg_base_context: 25_000,
      base_delta_pct: -20.0,
    },
  });

  assert.match(historySummaryEl.innerHTML, /TB Nền Step 1:\s*22\.5K/);
  assert.match(historySummaryEl.innerHTML, /TB Peak:\s*220\.0K/);
  assert.match(historySummaryEl.innerHTML, /-20\.0%/);
  assert.doesNotMatch(historyListEl.innerHTML, /<img\b/i, 'FM-H05: XSS title must be escaped');
  assert.match(historyListEl.innerHTML, /&lt;img src=x onerror=alert\(1\)&gt;/);
  assert.match(historyListEl.innerHTML, /history-row-current/);
  assert.match(historyListEl.innerHTML, /Hiện tại/);

  // Audit fix regression: monotonic historyReqSeq prevents dropped limit-switch requests, and unmetered current session with prev_count > 0 gets accurate wording
  assert.match(html, /let historyReqSeq = 0;/);
  assert.match(html, /if \(seq !== historyReqSeq\) return;/);
  assert.doesNotMatch(html, /historyInFlight/);

  renderHistory({
    ok: true,
    sessions: [
      {
        session_id: '22222222-3333-4444-8555-666666666666',
        title: 'Previous session',
        is_current: false,
        base_context: 25_000,
        peak_context: 120_000,
        cache_hit_pct: 92,
        cache_miss_count: 0,
        perf_zone: 'green',
      },
    ],
    summary: {
      count: 1,
      metered_count: 1,
      avg_base_context: 25_000,
      avg_peak_context: 120_000,
      prev_count: 1,
      prev_avg_base_context: 25_000,
      base_delta_pct: null,
    },
  });
  assert.match(historySummaryEl.innerHTML, /Phiên hiện tại chưa có dữ liệu để so sánh/);
});

test('GC-P01..P03, GC-P05 & FM-P02..P04 (v3.0 Slice 2A): Handoff presets, EN/VI bilingual UI, config defaultLang, and portable EN SKILL.md', async () => {
  // GC-P03 & FM-P02: config.json defaultLang support in analyzer.mjs
  const cfgPath = new URL('../sidecars/pulse/config.json', import.meta.url);
  const loadedCfg = await loadConfig(cfgPath);
  assert.equal(loadedCfg.defaultLang, 'en');

  const enReport = analyzeTranscriptText(
    makeJsonl([
      { step_index: 0, type: 'USER_INPUT', created_at: '2026-12-10T06:00:00Z', content: 'Check lang' },
      { step_index: 1, type: 'PLANNER_RESPONSE', model: 'gemini-4-neon-high', created_at: '2026-12-10T06:00:02Z', input_tokens: 20_000, cache_read_tokens: 0, output_tokens: 300 },
    ]),
    VALID_UUID,
    { ...TEST_CONFIG, defaultLang: 'en' },
  );
  assert.equal(enReport.default_lang, 'en');

  const badLangReport = analyzeTranscriptText(
    makeJsonl([{ step_index: 0, type: 'USER_INPUT', created_at: '2026-12-10T06:00:00Z', content: 'Bad lang' }]),
    VALID_UUID,
    { ...TEST_CONFIG, defaultLang: 'fr' },
  );
  assert.equal(badLangReport.default_lang, 'vi');

  // GC-P01 & FM-P02/P03: Pure helpers in index.html for normalizeLang, normalizeHandoffConfig, buildHandoffPrompt
  const html = readFileSync(new URL('../sidecars/pulse/index.html', import.meta.url), 'utf8');
  const extractFn = (name) => {
    const startIdx = html.indexOf(`function ${name}(`);
    assert.notEqual(startIdx, -1, `index.html must define ${name}()`);
    const braceStart = html.indexOf('{', startIdx);
    let depth = 0;
    for (let i = braceStart; i < html.length; i++) {
      if (html[i] === '{') depth += 1;
      else if (html[i] === '}') {
        depth -= 1;
        if (depth === 0) return html.slice(startIdx, i + 1);
      }
    }
    throw new Error(`Unbalanced braces for ${name}()`);
  };

  const normalizeLang = new Function(`return (${extractFn('normalizeLang')})`)();
  assert.equal(normalizeLang('en', 'vi'), 'en');
  assert.equal(normalizeLang('vi', 'en'), 'vi');
  assert.equal(normalizeLang('fr', 'en'), 'en');
  assert.equal(normalizeLang(null, 'vi'), 'vi');

  const normalizeHandoffConfig = new Function(`return (${extractFn('normalizeHandoffConfig')})`)();
  assert.deepEqual(normalizeHandoffConfig(null), { preset: 'universal', custom: '' });
  assert.deepEqual(normalizeHandoffConfig({ preset: 'invalid', custom: 'x' }), { preset: 'universal', custom: 'x' });
  assert.deepEqual(normalizeHandoffConfig({ preset: 'file', custom: '' }), { preset: 'file', custom: '' });
  assert.deepEqual(normalizeHandoffConfig({ preset: 'custom', custom: '  My prompt  ' }), { preset: 'custom', custom: '  My prompt  ' });

  const buildHandoffPrompt = new Function(
    'cfg',
    'lang',
    `${extractFn('normalizeLang')}\n${extractFn('normalizeHandoffConfig')}\n${extractFn('buildHandoffPrompt')}\nreturn buildHandoffPrompt(cfg, lang);`,
  );

  // Universal preset (EN & VI): self-contained without requiring external handoff files
  const uniEn = buildHandoffPrompt({ preset: 'universal', custom: '' }, 'en');
  assert.match(uniEn, /without creating any file/i);
  assert.match(uniEn, /starter prompt/i);

  const uniVi = buildHandoffPrompt({ preset: 'universal', custom: '' }, 'vi');
  assert.match(uniVi, /không cần tạo file/i);
  assert.match(uniVi, /prompt mồi/i);

  // File Handoff preset (EN & VI): keeps non-overwrite safety + starter prompt
  const fileEn = buildHandoffPrompt({ preset: 'file', custom: '' }, 'en');
  assert.match(fileEn, /HANDOFF/i);
  assert.match(fileEn, /without deleting|do not delete/i);
  const fileVi = buildHandoffPrompt({ preset: 'file', custom: '' }, 'vi');
  assert.match(fileVi, /HANDOFF/i);
  assert.match(fileVi, /không xóa/i);

  // Custom preset + FM-P03 empty whitespace fallback to Universal
  assert.equal(buildHandoffPrompt({ preset: 'custom', custom: '  Save to docs/NOTES.md  ' }, 'en'), 'Save to docs/NOTES.md');
  assert.equal(buildHandoffPrompt({ preset: 'custom', custom: '   \n\t  ' }, 'en'), uniEn);

  // GC-P02 & FM-P04: UI contains langBar, handoffPresetBar, inpHandoffCustom, btnResetHandoff, and EN/VI dictionary
  assert.match(html, /id="langBar"/);
  assert.match(html, /data-lang="en"/);
  assert.match(html, /data-lang="vi"/);
  assert.match(html, /id="handoffPresetBar"/);
  assert.match(html, /data-handoff-preset="universal"/);
  assert.match(html, /data-handoff-preset="file"/);
  assert.match(html, /data-handoff-preset="custom"/);
  assert.match(html, /id="inpHandoffCustom"/);
  assert.match(html, /id="btnResetHandoff"/);
  assert.match(html, /STORAGE_LANG_KEY\s*=\s*['"]sessionPulse\.lang\.v1['"]/);
  assert.match(html, /Copy handoff prompt to save session state/, 'P1: index.html must use generic handoff tooltip');
  assert.match(html, /Updated at \$\{timeLabel\}/, 'P2: Refresh button must support EN state and reset');
  assert.match(html, /Idle: \$\{idleDurEn\}/, 'P2: Idle indicator must translate to EN');
  assert.match(html, /Theme Mode & Accent Colors/, 'P2: Appearance settings must translate to EN');

  // GC-P05: SKILL.md is portable English, adapts to user chat language, guards IDE/VS Code pill, zero internal strings
  const skillMd = readFileSync(new URL('../skills/session-health/SKILL.md', import.meta.url), 'utf8');
  assert.match(skillMd, /^---\r?\nname:\s*session-health\r?\ndescription:\s*Check\b/i);
  assert.match(skillMd, /same language|user's language/i);
  assert.doesNotMatch(skillMd, /https?:\/\//i);
});

test('GC-S01..S05 & FM-S01..S05: persistent preferences store, path resolution, partial updates, and validation', async () => {
  // GC-S02: Path resolution prefers ANTIGRAVITY_EXECUTABLE_DATA_DIR and falls back outside plugin dir
  const execDir = join(tmpdir(), 'agy-exec-data-dir');
  assert.equal(
    resolvePreferencesPath({ env: { ANTIGRAVITY_EXECUTABLE_DATA_DIR: execDir }, home: 'C:\\Users\\Demo' }),
    join(execDir, 'preferences.json'),
  );
  const geminiFallback = resolvePreferencesPath({
    env: { ANTIGRAVITY_GEMINI_DIR: join(tmpdir(), 'demo-gemini') },
    home: 'C:\\Users\\Demo',
  });
  assert.equal(geminiFallback, join(tmpdir(), 'demo-gemini', 'config', 'session-pulse-preferences.json'));
  assert.equal(
    resolvePreferencesPath({ env: { ANTIGRAVITY_EXECUTABLE_DATA_DIR: 'relative/path' }, home: join(tmpdir(), 'h') }),
    join(tmpdir(), 'h', '.gemini', 'config', 'session-pulse-preferences.json'),
  );

  const dir = mkdtempSync(join(tmpdir(), 'sp-prefs-'));
  try {
    const prefsPath = join(dir, 'nested', 'preferences.json');
    const store = createPreferencesStore(prefsPath);

    // FM-S01: Missing file returns clean defaults without throwing
    const initRes = await store.load();
    assert.equal(initRes.ok, true);
    assert.equal(initRes.exists, false);
    assert.deepEqual(initRes.preferences, DEFAULT_PREFERENCES);

    // GC-S01: Save all 5 preference groups and reload from a brand new store instance
    const saveAll = await store.update({
      lang: 'vi',
      viewMode: 'detail',
      handoff: { preset: 'custom', custom: 'Update docs/HANDOFF.md' },
      thresholds: { perfWarn: 120_000, perfCrit: 250_000 },
      appearance: {
        themeMode: 'dark',
        preset: 'emerald',
        accentColor: '',
        chartCache: '#0d9488',
        chartNew: '#d97706',
        chartOut: '#2563eb',
      },
    });
    assert.equal(saveAll.ok, true);
    assert.equal(saveAll.preferences.lang, 'vi');
    assert.equal(saveAll.preferences.viewMode, 'detail');
    assert.deepEqual(saveAll.preferences.handoff, { preset: 'custom', custom: 'Update docs/HANDOFF.md' });
    assert.deepEqual(saveAll.preferences.thresholds, { perfWarn: 120_000, perfCrit: 250_000 });
    assert.equal(saveAll.preferences.appearance.themeMode, 'dark');
    assert.equal(saveAll.preferences.appearance.preset, 'emerald');

    const freshStore = createPreferencesStore(prefsPath);
    const reloaded = await freshStore.load();
    assert.equal(reloaded.ok, true);
    assert.equal(reloaded.exists, true);
    assert.deepEqual(reloaded.preferences, saveAll.preferences);

    // GC-S03: Partial update only updates requested keys and preserves others
    const partial = await freshStore.update({ lang: 'en' });
    assert.equal(partial.ok, true);
    assert.equal(partial.preferences.lang, 'en');
    assert.equal(partial.preferences.viewMode, 'detail');
    assert.deepEqual(partial.preferences.handoff, { preset: 'custom', custom: 'Update docs/HANDOFF.md' });
    assert.deepEqual(partial.preferences.thresholds, { perfWarn: 120_000, perfCrit: 250_000 });

    // GC-S04: Resetting thresholds or handoff clears/resets only that slice
    const resetHandoff = await freshStore.update({ handoff: { preset: 'universal', custom: '' }, thresholds: null });
    assert.equal(resetHandoff.ok, true);
    assert.deepEqual(resetHandoff.preferences.handoff, { preset: 'universal', custom: '' });
    assert.equal(resetHandoff.preferences.thresholds, null);
    assert.equal(resetHandoff.preferences.lang, 'en');

    // FM-S02: Independent assertions for invalid lang, thresholds, appearance, empty patch, and prototype pollution
    assert.deepEqual(mergePreferences(resetHandoff.preferences, { lang: 'fr' }), { ok: false, error: 'invalid-lang' });
    assert.deepEqual(
      mergePreferences(resetHandoff.preferences, { thresholds: { perfWarn: 300_000, perfCrit: 100_000 } }),
      { ok: false, error: 'invalid-thresholds' },
    );
    assert.deepEqual(
      mergePreferences(resetHandoff.preferences, { thresholds: { perfWarn: true, perfCrit: 200_000 } }),
      { ok: false, error: 'invalid-thresholds' },
    );
    assert.deepEqual(
      mergePreferences(resetHandoff.preferences, { appearance: { themeMode: 'neon', preset: 'blue' } }),
      { ok: false, error: 'invalid-theme-mode' },
    );
    assert.deepEqual(
      mergePreferences(resetHandoff.preferences, { appearance: { themeMode: 'dark', preset: 'rainbow' } }),
      { ok: false, error: 'invalid-accent-preset' },
    );
    assert.deepEqual(mergePreferences(resetHandoff.preferences, { unknownKey: 1 }), { ok: false, error: 'empty-patch' });

    const protoPatch = JSON.parse('{"lang":"vi","__proto__":{"polluted":true}}');
    const protoResult = mergePreferences(resetHandoff.preferences, protoPatch);
    assert.equal(protoResult.ok, true);
    assert.equal(({}).polluted, undefined);

    const badHex = mergePreferences(resetHandoff.preferences, {
      appearance: { themeMode: 'dark', preset: 'custom', accentColor: 'javascript:alert(1)' },
    });
    assert.equal(badHex.ok, true);
    assert.equal(badHex.preferences.appearance.accentColor, '');

    // parsePrefsPayload handles object, raw JSON string, wrapped payload string, and malformed JSON
    assert.deepEqual(parsePrefsPayload({ lang: 'vi' }), { lang: 'vi' });
    assert.deepEqual(parsePrefsPayload('{"lang":"en"}'), { lang: 'en' });
    assert.deepEqual(parsePrefsPayload({ payload: '{"viewMode":"detail"}' }), { viewMode: 'detail' });
    assert.equal(parsePrefsPayload('{bad-json'), null);

    // FM-S03: Reject oversized custom handoff prompt (> 16KB)
    const hugePrompt = await freshStore.update({
      handoff: { preset: 'custom', custom: 'x'.repeat(16_385) },
    });
    assert.equal(hugePrompt.ok, false);
    assert.equal(hugePrompt.error, 'custom-too-long');

    // FM-S05: Concurrent updates serialize cleanly without losing either field
    const [c1, c2] = await Promise.all([
      freshStore.update({ lang: 'vi' }),
      freshStore.update({ viewMode: 'compact' }),
    ]);
    assert.equal(c1.ok, true);
    assert.equal(c2.ok, true);
    const afterConcurrent = await freshStore.load();
    assert.equal(afterConcurrent.preferences.lang, 'vi');
    assert.equal(afterConcurrent.preferences.viewMode, 'compact');

    // FM-S01: Corrupted JSON on disk recovers cleanly to defaults
    writeFileSync(prefsPath, '{not-valid-json', 'utf8');
    const corrupted = await freshStore.load();
    assert.equal(corrupted.ok, true);
    assert.equal(corrupted.exists, false);
    assert.deepEqual(corrupted.preferences, DEFAULT_PREFERENCES);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('GC-S04 & GC-S05 & FM-S04: main.mjs routes and index.html frontend persistence hydration, debounce, race guard, and error surface', async () => {
  const mainSrc = readFileSync(new URL('../sidecars/pulse/main.mjs', import.meta.url), 'utf8');
  assert.match(mainSrc, /\/api\/preferences/);
  assert.match(mainSrc, /\/api\/preferences\/save/);
  assert.match(mainSrc, /preferences:/);

  const html = readFileSync(new URL('../sidecars/pulse/index.html', import.meta.url), 'utf8');
  const scriptBody = html.match(/<script>([\s\S]*?)<\/script>/i)[1];

  const storageMap = new Map();
  const elements = new Map();
  const fetchCalls = [];
  const clipboardCalls = [];
  const timers = new Map();
  let nextTimerId = 1;
  let deferredSessionResolve = null;
  let saveHandler = async () => ({ ok: true, status: 200, async json() { return { ok: true }; } });

  const makeClassList = () => {
    const set = new Set();
    return {
      add: (...cls) => cls.forEach((c) => set.add(c)),
      remove: (...cls) => cls.forEach((c) => set.delete(c)),
      toggle: (c, force) => {
        if (force === undefined) { if (set.has(c)) set.delete(c); else set.add(c); }
        else if (force) set.add(c);
        else set.delete(c);
      },
      contains: (c) => set.has(c),
    };
  };

  const makeEl = (id = '', dataset = {}) => {
    const attrs = new Map();
    const listeners = new Map();
    let _innerHTML = '';
    const el = {
      id,
      dataset: { ...dataset },
      style: { props: new Map(), setProperty(k, v) { this.props.set(k, String(v)); }, removeProperty(k) { this.props.delete(k); } },
      hidden: false,
      disabled: false,
      open: false,
      value: '',
      textContent: '',
      title: '',
      scrollTop: 0,
      children: [],
      className: '',
      setAttribute(k, v) { attrs.set(k, String(v)); },
      getAttribute(k) { return attrs.get(k) ?? null; },
      addEventListener(type, fn) {
        if (!listeners.has(type)) listeners.set(type, []);
        listeners.get(type).push(fn);
      },
      dispatch(type, targetEl = el) {
        for (const fn of listeners.get(type) || []) fn({ target: targetEl });
      },
      querySelectorAll(sel) {
        if (sel.includes('data-lang')) return el.children.filter((c) => c.dataset.lang);
        if (sel.includes('data-handoff-preset')) return el.children.filter((c) => c.dataset.handoffPreset);
        if (sel.includes('data-view-mode')) return el.children.filter((c) => c.dataset.viewMode);
        if (sel.startsWith('.')) return el.children.filter((c) => c.className.split(/\s+/).includes(sel.slice(1)));
        return el.children;
      },
      closest(sel) {
        if (sel === '[data-lang]' && el.dataset.lang) return el;
        if (sel === '[data-handoff-preset]' && el.dataset.handoffPreset) return el;
        if (sel === '[data-view-mode]' && el.dataset.viewMode) return el;
        if (sel === '.seg-btn' && el.className.includes('seg-btn')) return el;
        return null;
      },
      focus() {}, select() {}, scrollIntoView() {}, contains() { return false; },
    };
    el.classList = makeClassList();
    Object.defineProperty(el, 'innerHTML', {
      get() { return _innerHTML; },
      set(v) { _innerHTML = String(v ?? ''); },
    });
    if (id) elements.set(id, el);
    return el;
  };

  for (const id of [
    'liveDot', 'viewModeBar', 'modelBadge', 'btnRefresh', 'stateBanner', 'appView',
    'compactView', 'compactHeader', 'compactMetaBar', 'compactIdleBadge', 'compactBar', 'compactCols',
    'compactIdleHint', 'compactFooterHint', 'btnCopyHandoffCompact', 'btnGoDetail',
    'detailView', 'statusHeader', 'statusRing', 'statusHeroInfo', 'statusBody',
    'btnCopyHandoff', 'copyFeedback', 'copyFallbackBox', 'accDetails', 'trendBadge',
    'chartSvgHost', 'chartTip', 'tabsBar', 'tabPanel', 'settingsMeta',
    'inpPerfWarn', 'inpPerfCrit', 'btnApplyThresholds', 'btnResetThresholds',
    'settingsMsg', 'themeModeBar', 'accentPresetBar', 'inpAccentColor',
    'inpColorCache', 'inpColorNew', 'inpColorOut', 'btnResetAppearance',
    'accSettings', 'langBar', 'handoffPresetBar', 'handoffHint', 'inpHandoffCustom',
    'btnResetHandoff', 'prefsSyncStatus', 'prefsToast',
  ]) makeEl(id);

  elements.get('accSettings').open = false;
  elements.get('prefsToast').hidden = true;

  const btnLangEn = makeEl('', { lang: 'en' }); btnLangEn.className = 'seg-btn';
  const btnLangVi = makeEl('', { lang: 'vi' }); btnLangVi.className = 'seg-btn';
  elements.get('langBar').children = [btnLangEn, btnLangVi];

  const btnPresetUni = makeEl('', { handoffPreset: 'universal' }); btnPresetUni.className = 'seg-btn';
  const btnPresetCustom = makeEl('', { handoffPreset: 'custom' }); btnPresetCustom.className = 'seg-btn';
  elements.get('handoffPresetBar').children = [btnPresetUni, btnPresetCustom];

  const btnViewCompact = makeEl('', { viewMode: 'compact' }); btnViewCompact.className = 'seg-btn';
  const btnViewDetail = makeEl('', { viewMode: 'detail' }); btnViewDetail.className = 'seg-btn';
  elements.get('viewModeBar').children = [btnViewCompact, btnViewDetail];

  const doc = {
    hidden: false, activeElement: null,
    documentElement: makeEl('html'), body: makeEl('body'), head: makeEl('head'),
    getElementById: (id) => elements.get(id) || null,
    createElement: () => makeEl(),
  };

  const sessionPayload = {
    ok: true,
    session_id: VALID_UUID,
    title: 'Hydration test',
    last_model: 'gemini-4-neon-high',
    primary_model: 'gemini-4-neon-high',
    context_window: 1_000_000,
    perf_warn: 150_000,
    perf_crit: 300_000,
    config_perf_warn: 150_000,
    config_perf_crit: 300_000,
    default_lang: 'en',
    last_step_timestamp: Math.floor(Date.now() / 1000) - 5,
    user_turn_count: 1,
    token_step_count: 1,
    tool_call_count: 0,
    error_count: 0,
    cache_miss_count: 0,
    tokens_reloaded_by_miss: 0,
    model_switch_count: 0,
    cache_miss_events: [],
    totals: {
      base_context: 10_000, session_growth: 0, current_context: 10_000, peak_context: 10_000,
      tokens_saved_by_cache: 0, cache_hit_pct: 0, total_input_tokens: 10_000,
      total_uncached_input_tokens: 10_000, total_cache_read_tokens: 0, total_output_tokens: 200,
    },
    optimum: { zone: 'green', score: 100, label: 'Mới bắt đầu', advice: 'OK', reason: 'OK' },
    steps: [{ step_index: 1, turn_index: 1, has_usage: true, delta_context: 10_000, uncached_input_tokens: 10_000, cached_tokens: 0, output_tokens: 200, cache_hit_rate: 0, tools: [] }],
    turns: [{ turn_index: 1, step_count: 1, total_tokens: 10_200, uncached_input_tokens: 10_000, output_tokens: 200, text: 'Hi' }],
    preferences: {
      version: 1,
      lang: 'vi',
      viewMode: 'detail',
      handoff: { preset: 'custom', custom: 'Save to docs/HANDOFF.md' },
      thresholds: { perfWarn: 120_000, perfCrit: 250_000 },
      appearance: { themeMode: 'dark', preset: 'emerald', accentColor: '', chartCache: '', chartNew: '', chartOut: '' },
    },
  };

  const sandbox = {
    window: {
      sidecar: {
        conversationId: VALID_UUID,
        async fetch(url, opts = {}) {
          fetchCalls.push({ url, opts });
          if (url === '/api/preferences/save') {
            return saveHandler(opts);
          }
          if (deferredSessionResolve) {
            return new Promise((resolve) => { deferredSessionResolve = resolve; });
          }
          return { ok: true, status: 200, async json() { return sessionPayload; } };
        },
      },
      matchMedia: () => ({ matches: false, addEventListener() {} }),
    },
    document: doc,
    location: { search: '' },
    localStorage: {
      getItem: (k) => (storageMap.has(k) ? storageMap.get(k) : null),
      setItem: (k, v) => storageMap.set(k, String(v)),
      removeItem: (k) => storageMap.delete(k),
    },
    navigator: { clipboard: { async writeText(txt) { clipboardCalls.push(txt); } } },
    getComputedStyle: () => ({ getPropertyValue: () => '', backgroundColor: '' }),
    setInterval: () => 1,
    setTimeout: (fn, ms) => {
      const id = nextTimerId++;
      timers.set(id, { fn, ms });
      return id;
    },
    clearTimeout: (id) => { timers.delete(id); },
    URLSearchParams, Date, Math, Number, String, Boolean, Array, Set, Object, JSON,
  };
  sandbox.globalThis = sandbox;

  // Hold initial /api/session response to test pre-hydration dirtyPrefKeys protection
  deferredSessionResolve = true;
  vm.runInNewContext(scriptBody, sandbox);

  // User clicks Compact->Detail before /api/session responds; backend has viewMode='detail', user clicks 'compact' after switching
  elements.get('viewModeBar').dispatch('click', btnViewDetail);
  elements.get('viewModeBar').dispatch('click', btnViewCompact);
  assert.equal(elements.get('compactView').hidden, false);

  // Now resolve initial /api/session with backend preferences (viewMode='detail', lang='vi', custom handoff)
  const resolveFn = deferredSessionResolve;
  deferredSessionResolve = null;
  resolveFn({ ok: true, status: 200, async json() { return sessionPayload; } });
  await new Promise((r) => setTimeout(r, 20));

  // dirtyPrefKeys keeps user's pre-hydration viewMode ('compact'), while hydrating lang='vi' & custom handoff
  assert.equal(elements.get('compactView').hidden, false);
  assert.equal(doc.documentElement.lang, 'vi');
  assert.equal(elements.get('inpHandoffCustom').value, 'Save to docs/HANDOFF.md');
  assert.equal(storageMap.get('sessionPulse.lang.v1'), 'vi');

  // Debounce 350ms test on inpHandoffCustom: typing twice only schedules 1 timer, zero POSTs until timer fires
  const savesBeforeInput = fetchCalls.filter((c) => c.url === '/api/preferences/save').length;
  elements.get('inpHandoffCustom').value = 'Draft 1';
  elements.get('inpHandoffCustom').dispatch('input');
  elements.get('inpHandoffCustom').value = 'Draft 2';
  elements.get('inpHandoffCustom').dispatch('input');
  assert.equal(fetchCalls.filter((c) => c.url === '/api/preferences/save').length, savesBeforeInput);
  const debounceTimers = [...timers.entries()].filter(([, t]) => t.ms === 350);
  assert.equal(debounceTimers.length, 1);

  // Clicking Copy Handoff flushes the pending 350ms timer immediately and cancels it
  elements.get('btnCopyHandoff').dispatch('click');
  await new Promise((r) => setTimeout(r, 10));
  assert.equal([...timers.values()].filter((t) => t.ms === 350).length, 0);
  const flushedSave = fetchCalls.filter((c) => c.url === '/api/preferences/save').at(-1);
  assert.deepEqual(JSON.parse(flushedSave.opts.body), { handoff: { preset: 'custom', custom: 'Draft 2' } });
  assert.equal(clipboardCalls[0], 'Draft 2');

  // Out-of-order response race: older failing save resolving AFTER newer succeeding save must NOT clobber status
  let resolveSlowFail;
  let callNum = 0;
  saveHandler = () => {
    callNum += 1;
    if (callNum === 1) {
      return new Promise((r) => {
        resolveSlowFail = () => r({ ok: false, status: 500, async json() { return { ok: false, error: 'write-failed', message: 'EACCES' }; } });
      });
    }
    return Promise.resolve({ ok: true, status: 200, async json() { return { ok: true }; } });
  };
  elements.get('langBar').dispatch('click', btnLangEn); // seq 1 (slow fail)
  elements.get('langBar').dispatch('click', btnLangVi); // seq 2 (fast ok)
  await new Promise((r) => setTimeout(r, 10));
  assert.match(elements.get('prefsSyncStatus').textContent, /Đã lưu/);
  resolveSlowFail();
  await new Promise((r) => setTimeout(r, 10));
  assert.match(elements.get('prefsSyncStatus').textContent, /Đã lưu/);

  // Non-2xx HTTP 400 error body is parsed and surfaced in #prefsToast when #accSettings is collapsed
  saveHandler = async () => ({
    ok: false,
    status: 400,
    async json() { return { ok: false, error: 'custom-too-long', message: 'Too long' }; },
  });
  elements.get('accSettings').open = false;
  elements.get('langBar').dispatch('click', btnLangEn);
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(elements.get('prefsToast').hidden, false);
  assert.match(elements.get('prefsToast').textContent, /16384/);
});

test('Skills Tab G1 & G2: detects custom workspace/global skills and excludes built-in & plugin skills (including nested)', () => {
  // G1: Workspace custom skill with escaped quotes and Windows backslashes
  assert.deepEqual(
    detectCustomSkillCall({
      name: 'read_file',
      args: { Path: '"C:\\\\workspace\\\\my-app\\\\.agents\\\\skills\\\\verification-before-completion\\\\SKILL.md"' },
    }),
    { name: 'verification-before-completion', source: 'workspace' },
  );

  // Alternate workspace roots (.agent, _agents, _agent, .claude) + view_file + lowercase path/skill.md + JSON string args
  assert.deepEqual(
    detectCustomSkillCall({
      name: 'view_file',
      args: JSON.stringify({ path: '/repo/.agent/skills/ba-vibe-builder/skill.md' }),
    }),
    { name: 'ba-vibe-builder', source: 'workspace' },
  );
  assert.deepEqual(
    detectCustomSkillCall({
      name: 'read_file',
      args: { AbsolutePath: 'D:/work/_agents/skills/dept-finance/SKILL.md' },
    }),
    { name: 'dept-finance', source: 'workspace' },
  );
  // Empty Path string must not shadow fallback AbsolutePath
  assert.deepEqual(
    detectCustomSkillCall({
      name: 'read_file',
      args: { Path: '', AbsolutePath: '/repo/_agent/skills/custom-a/SKILL.md' },
    }),
    { name: 'custom-a', source: 'workspace' },
  );
  assert.deepEqual(
    detectCustomSkillCall({
      name: 'read_file',
      args: { Path: '/repo/.claude/skills/custom-b/SKILL.md' },
    }),
    { name: 'custom-b', source: 'workspace' },
  );

  // G2 (global custom skills included)
  assert.deepEqual(
    detectCustomSkillCall({
      name: 'read_file',
      args: { Path: '/home/dev/.gemini/config/skills/my-global-skill/SKILL.md' },
    }),
    { name: 'my-global-skill', source: 'global' },
  );
  assert.deepEqual(
    detectCustomSkillCall({
      name: 'read_file',
      args: { Path: 'C:\\Users\\dev\\.gemini\\antigravity\\skills\\global-helper\\SKILL.md' },
    }),
    { name: 'global-helper', source: 'global' },
  );
  assert.deepEqual(
    detectCustomSkillCall({
      name: 'read_file',
      args: { Path: '/home/dev/.gemini/skills/personal-rule/SKILL.md' },
    }),
    { name: 'personal-rule', source: 'global' },
  );

  // G2 (Antigravity built-in and plugin skills — including nested .agents/.claude/.gemini trees — must be EXCLUDED)
  for (const excludedPath of [
    'C:\\Users\\dev\\.gemini\\antigravity\\builtin\\skills\\agy-customizations\\SKILL.md',
    '/home/dev/.gemini/antigravity/builtin/core/.agents/skills/internal/SKILL.md',
    '/home/dev/.gemini/config/plugins/session-pulse/skills/session-health/SKILL.md',
    '/home/dev/.gemini/config/plugins/my-plugin/.agents/skills/foo/SKILL.md',
    'C:\\Users\\dev\\.gemini\\antigravity\\plugins\\vendor\\.claude\\skills\\bar\\SKILL.md',
    '/home/dev/.gemini/config/plugins/my-plugin/.gemini/skills/baz/SKILL.md',
    '/home/dev/.gemini/antigravity/plugins/vendor/skills/third-party/SKILL.md',
  ]) {
    assert.equal(
      detectCustomSkillCall({ name: 'read_file', args: { Path: excludedPath } }),
      null,
      `Expected system/plugin path to be excluded: ${excludedPath}`,
    );
  }
});

test('Skills Tab G3: merges repeated/case-insensitive reads, keeps workspace/global distinct, checks timestamps & sorting', () => {
  const jsonl = makeJsonl([
    { step_index: 0, type: 'USER_INPUT', created_at: '2026-12-11T06:00:00Z', content: 'Turn 1' },
    {
      step_index: 1,
      type: 'PLANNER_RESPONSE',
      model: 'gemini-4-neon-xhigh',
      created_at: '2026-12-11T06:00:02Z',
      input_tokens: 15_000,
      cache_read_tokens: 0,
      output_tokens: 400,
      tool_calls: [
        { name: 'read_file', args: { Path: '"D:\\\\proj\\\\.agents\\\\skills\\\\verification-before-completion\\\\SKILL.md"' } },
      ],
    },
    { step_index: 2, type: 'USER_INPUT', created_at: '2026-12-11T06:01:00Z', content: 'Turn 2' },
    {
      step_index: 3,
      type: 'PLANNER_RESPONSE',
      model: 'gemini-4-neon-xhigh',
      created_at: '2026-12-11T06:01:03Z',
      input_tokens: 4_000,
      cache_read_tokens: 15_000,
      output_tokens: 500,
      tool_calls: [
        { name: 'read_file', args: { Path: '"D:\\\\proj\\\\.agents\\\\skills\\\\ba-vibe-builder\\\\SKILL.md"', StartLine: '1', EndLine: '80' } },
      ],
    },
    { step_index: 4, type: 'USER_INPUT', created_at: '2026-12-11T06:02:00Z', content: 'Turn 3' },
    {
      step_index: 5,
      type: 'PLANNER_RESPONSE',
      model: 'gemini-4-neon-xhigh',
      created_at: '2026-12-11T06:02:04Z',
      input_tokens: 3_000,
      cache_read_tokens: 19_000,
      output_tokens: 500,
      tool_calls: [
        // Case-variant read of same workspace skill -> merges into 1 entry
        { name: 'read_file', args: { Path: '"D:\\\\proj\\\\.agents\\\\skills\\\\BA-Vibe-Builder\\\\SKILL.md"', StartLine: '78', EndLine: '98' } },
        // Same name in workspace + global -> stays 2 distinct entries, deduplicated in latest_turn_skills
        { name: 'read_file', args: { Path: '/repo/.agents/skills/shared-skill/SKILL.md' } },
        { name: 'read_file', args: { Path: '/home/dev/.gemini/config/skills/shared-skill/SKILL.md' } },
        // Built-in skill read in same turn must be ignored
        { name: 'read_file', args: { Path: '/home/dev/.gemini/antigravity/builtin/skills/agy-customizations/SKILL.md' } },
      ],
    },
  ]);

  const report = analyzeTranscriptText(jsonl, VALID_UUID, TEST_CONFIG);
  assert.equal(report.skills_count, 4);
  assert.equal(report.skills.length, 4);
  assert.deepEqual(report.latest_turn_skills, ['ba-vibe-builder', 'shared-skill']);

  // Most recent step (#5) first, tie-broken alphabetically then by source
  assert.equal(report.skills[0].name, 'ba-vibe-builder');
  assert.equal(report.skills[0].source, 'workspace');
  assert.equal(report.skills[0].count, 2);
  assert.equal(report.skills[0].first_turn, 2);
  assert.equal(report.skills[0].last_turn, 3);
  assert.deepEqual(report.skills[0].turns, [2, 3]);
  assert.equal(report.skills[0].first_step_index, 3);
  assert.equal(report.skills[0].last_step_index, 5);
  assert.equal(report.skills[0].first_timestamp, Math.floor(Date.parse('2026-12-11T06:01:03Z') / 1000));
  assert.equal(report.skills[0].last_timestamp, Math.floor(Date.parse('2026-12-11T06:02:04Z') / 1000));
  assert.equal(report.skills[0].in_latest_turn, true);

  assert.equal(report.skills[1].name, 'shared-skill');
  assert.equal(report.skills[1].source, 'global');
  assert.equal(report.skills[1].in_latest_turn, true);

  assert.equal(report.skills[2].name, 'shared-skill');
  assert.equal(report.skills[2].source, 'workspace');
  assert.equal(report.skills[2].in_latest_turn, true);

  assert.equal(report.skills[3].name, 'verification-before-completion');
  assert.equal(report.skills[3].source, 'workspace');
  assert.equal(report.skills[3].count, 1);
  assert.deepEqual(report.skills[3].turns, [1]);
  assert.equal(report.skills[3].in_latest_turn, false);
});

test('Skills Tab G4 & G5: excludes project SKILL.md, non-read tools, USER_INPUT/ERROR/CANCELED steps, and handles valid pre-turn skills', () => {
  const jsonl = makeJsonl([
    // Valid pre-turn skill (turn_index = 0) + excluded calls in same step
    {
      step_index: 0,
      type: 'PLANNER_RESPONSE',
      status: 'DONE',
      model: 'gemini-4-neon-xhigh',
      tool_calls: [
        { name: 'read_file', args: { Path: '/repo/.agents/skills/pre-turn-skill/SKILL.md' } },
        // Project repo data SKILL.md -> MUST ignore
        { name: 'read_file', args: { Path: '"D:\\\\proj\\\\my-bot\\\\data\\\\skills\\\\ba\\\\ba-coach-master\\\\SKILL.md"' } },
        // Non-read tools -> MUST ignore
        { name: 'edit_file', args: { Path: '"D:\\\\proj\\\\.agents\\\\skills\\\\ba-vibe-builder\\\\SKILL.md"' } },
        { name: 'write_file', args: { Path: '"D:\\\\proj\\\\.agents\\\\skills\\\\new-skill\\\\SKILL.md"' } },
        { name: 'run_command', args: { CommandLine: 'cat .agents/skills/ba-vibe-builder/SKILL.md' } },
        // Reading a reference file inside a skill folder -> MUST ignore
        { name: 'read_file', args: { Path: '"D:\\\\proj\\\\.agents\\\\skills\\\\code-review-and-quality\\\\references\\\\shared\\\\security-checklist.md"' } },
        // Malformed JSON args & missing Path & path traversal name -> MUST ignore safely
        { name: 'read_file', args: '{broken-json' },
        { name: 'read_file', args: {} },
        { name: 'read_file', args: { Path: '/repo/.agents/skills/../SKILL.md' } },
      ],
    },
    // USER_INPUT with tool_calls must NOT register a skill
    {
      step_index: 1,
      type: 'USER_INPUT',
      created_at: '2026-12-11T06:00:00Z',
      content: 'Normal chat',
      tool_calls: [{ name: 'read_file', args: { Path: '/repo/.agents/skills/user-input-ignored/SKILL.md' } }],
    },
    // Failed / canceled / error-bearing steps must NOT register skills
    {
      step_index: 2,
      type: 'PLANNER_RESPONSE',
      status: 'ERROR',
      model: 'gemini-4-neon-xhigh',
      created_at: '2026-12-11T06:00:02Z',
      tool_calls: [{ name: 'read_file', args: { Path: '/repo/.agents/skills/failed-read/SKILL.md' } }],
    },
    {
      step_index: 3,
      type: 'PLANNER_RESPONSE',
      status: 'CANCELED',
      model: 'gemini-4-neon-xhigh',
      created_at: '2026-12-11T06:00:03Z',
      tool_calls: [{ name: 'read_file', args: { Path: '/repo/.agents/skills/canceled-read/SKILL.md' } }],
    },
    {
      step_index: 4,
      type: 'PLANNER_RESPONSE',
      status: 'DONE',
      error: 'ENOENT: file not found',
      model: 'gemini-4-neon-xhigh',
      created_at: '2026-12-11T06:00:04Z',
      tool_calls: [{ name: 'read_file', args: { Path: '/repo/.agents/skills/errtext-read/SKILL.md' } }],
    },
  ]);

  const report = analyzeTranscriptText(jsonl, VALID_UUID, TEST_CONFIG);
  assert.equal(report.skills_count, 1);
  assert.equal(report.skills[0].name, 'pre-turn-skill');
  assert.deepEqual(report.skills[0].turns, []);
  assert.equal(report.skills[0].first_turn, 0);
  assert.equal(report.skills[0].last_turn, 0);
  assert.equal(report.skills[0].in_latest_turn, false);
  assert.deepEqual(report.latest_turn_skills, []);
});

test('Skills Tab CLI & UI: buildHealthSummary and index.html handle latest-turn disambiguation, no-new-skill summary, XSS, i18n, and session switch', async () => {
  const { buildHealthSummary } = await import('../skills/session-health/scripts/check_health.mjs');

  const jsonl = makeJsonl([
    { step_index: 0, type: 'USER_INPUT', created_at: '2026-12-11T06:00:00Z', content: 'Build feature' },
    {
      step_index: 1,
      type: 'PLANNER_RESPONSE',
      model: 'gemini-4-neon-xhigh',
      created_at: '2026-12-11T06:00:02Z',
      input_tokens: 12_000,
      cache_read_tokens: 0,
      output_tokens: 300,
      tool_calls: [
        { name: 'read_file', args: { Path: '/repo/.agents/skills/ba-vibe-builder/SKILL.md' } },
      ],
    },
  ]);
  const report = analyzeTranscriptText(jsonl, VALID_UUID, TEST_CONFIG);
  const summary = buildHealthSummary(report);
  assert.equal(summary.skills_count, 1);
  assert.equal(summary.skills.length, 1);
  assert.equal(summary.skills[0].name, 'ba-vibe-builder');
  assert.deepEqual(summary.latest_turn_skills, ['ba-vibe-builder']);

  // UI contract verification via index.html markup + vm sandbox rendering
  const html = readFileSync(new URL('../sidecars/pulse/index.html', import.meta.url), 'utf8');
  assert.match(html, /data-tab="skills"/, 'index.html must include a Skills tab button');
  assert.match(html, /activeTab === ['"]skills['"]/, 'renderTabs must handle activeTab === "skills"');
  assert.match(html, /\.tabs\s*\{[^}]*flex-wrap:\s*wrap;/, '.tabs must wrap cleanly on narrow panels');
  assert.match(html, /\.tab-btn\s*\{[^}]*white-space:\s*nowrap;/, '.tab-btn must not split across lines');

  const scriptMatch = html.match(/<script>([\s\S]*?)<\/script>/);
  assert.ok(scriptMatch, 'index.html must contain inline script');
  const scriptBody = scriptMatch[1];

  function makeEl(id, extra = {}) {
    const classes = new Set();
    const listeners = new Map();
    return {
      id,
      value: '',
      textContent: '',
      innerHTML: '',
      hidden: false,
      disabled: false,
      open: false,
      scrollTop: 0,
      style: { setProperty() {}, removeProperty() {} },
      dataset: {},
      classList: {
        add: (...c) => c.forEach((x) => classes.add(x)),
        remove: (...c) => c.forEach((x) => classes.delete(x)),
        toggle: (c, force) => (force === undefined ? (classes.has(c) ? classes.delete(c) : classes.add(c)) : (force ? classes.add(c) : classes.delete(c))),
        contains: (c) => classes.has(c),
      },
      setAttribute() {},
      getAttribute() { return ''; },
      addEventListener(ev, fn) { listeners.set(ev, fn); },
      dispatch(ev, target) {
        const fn = listeners.get(ev);
        if (fn) fn({ target: target || this, preventDefault() {} });
      },
      closest() { return null; },
      querySelector() { return null; },
      querySelectorAll() { return []; },
      ...extra,
    };
  }

  const btnSteps = makeEl('btnSteps', { dataset: { tab: 'steps' } });
  const btnTurns = makeEl('btnTurns', { dataset: { tab: 'turns' } });
  const btnTools = makeEl('btnTools', { dataset: { tab: 'tools' } });
  const btnSkills = makeEl('tabSkillsBtn', { dataset: { tab: 'skills' } });
  [btnSteps, btnTurns, btnTools, btnSkills].forEach((b) => { b.closest = () => b; });

  const btnLangVi = makeEl('btnLangVi', { dataset: { lang: 'vi' } });
  const btnLangEn = makeEl('btnLangEn', { dataset: { lang: 'en' } });
  [btnLangVi, btnLangEn].forEach((b) => { b.closest = () => b; });

  const elements = new Map();
  elements.set('tabSkillsBtn', btnSkills);
  elements.set('tabsBar', makeEl('tabsBar', { querySelectorAll: () => [btnSteps, btnTurns, btnTools, btnSkills] }));
  elements.set('langBar', makeEl('langBar', { querySelectorAll: () => [btnLangVi, btnLangEn] }));

  const getOrCreateEl = (id) => {
    if (!elements.has(id)) elements.set(id, makeEl(id));
    return elements.get(id);
  };

  const doc = {
    documentElement: { lang: 'vi', dataset: {}, style: { setProperty() {}, removeProperty() {} }, classList: { add() {}, remove() {}, toggle() {} } },
    body: { classList: { add() {}, remove() {}, toggle() {} } },
    getElementById: getOrCreateEl,
    querySelector: () => makeEl('q'),
    querySelectorAll: () => [],
  };

  const basePayload = {
    ok: true,
    session_id: VALID_UUID,
    title: 'Skills Tab Test',
    title_source: 'transcript',
    last_model: 'gemini-4-neon-xhigh',
    primary_model: 'gemini-4-neon-xhigh',
    context_window: 1_000_000,
    perf_warn: 150_000,
    perf_crit: 300_000,
    config_perf_warn: 150_000,
    config_perf_crit: 300_000,
    default_lang: 'vi',
    last_step_timestamp: 1765432920,
    user_turn_count: 3,
    token_step_count: 2,
    tool_call_count: 3,
    error_count: 0,
    cache_miss_count: 0,
    tokens_reloaded_by_miss: 0,
    model_switch_count: 0,
    cache_miss_events: [],
    totals: {
      base_context: 10_000, session_growth: 5_000, current_context: 15_000, peak_context: 15_000,
      tokens_saved_by_cache: 10_000, cache_hit_pct: 66.7, input_tokens: 15_000,
      uncached_input_tokens: 5_000, cached_tokens: 10_000, output_tokens: 300,
    },
    optimum: { state: 'wait', score: 100, label: 'Mới bắt đầu', perf_zone: 'green', perf_advice: 'OK', reason: 'OK' },
    token_trend: { trend_label: 'Ổn định', mean_tokens: 15_000 },
    steps: [],
    turns: [],
    tools: [{ name: 'read_file', count: 3 }],
    skills_count: 3,
    latest_turn_skills: ['shared', '<img src=x onerror=alert(1)>'],
    skills: [
      {
        name: 'shared',
        source: 'workspace',
        count: 2,
        first_turn: 2,
        last_turn: 3,
        turns: [2, 3],
        first_step_index: 3,
        last_step_index: 5,
        first_timestamp: 1765432860,
        last_timestamp: 1765432920,
        in_latest_turn: true,
      },
      {
        name: 'shared',
        source: 'global',
        count: 1,
        first_turn: 3,
        last_turn: 3,
        turns: [3],
        first_step_index: 5,
        last_step_index: 5,
        first_timestamp: 1765432920,
        last_timestamp: 1765432920,
        in_latest_turn: true,
      },
      {
        name: '<img src=x onerror=alert(1)>',
        source: 'global',
        count: 1,
        first_turn: 3,
        last_turn: 3,
        turns: [3],
        first_step_index: 5,
        last_step_index: 5,
        first_timestamp: 1765432920,
        last_timestamp: 1765432920,
        in_latest_turn: true,
      },
    ],
  };

  let sessionPayload = basePayload;
  const storageMap = new Map();
  const activeTimers = [];
  const sandbox = {
    window: {
      sidecar: {
        conversationId: VALID_UUID,
        async fetch(url) {
          if (url.startsWith('/api/session')) {
            return { ok: true, status: 200, async json() { return sessionPayload; } };
          }
          return { ok: true, status: 200, async json() { return { ok: true }; } };
        },
      },
      matchMedia: () => ({ matches: false, addEventListener() {} }),
    },
    document: doc,
    location: { search: '' },
    localStorage: {
      getItem: (k) => (storageMap.has(k) ? storageMap.get(k) : null),
      setItem: (k, v) => storageMap.set(k, String(v)),
      removeItem: (k) => storageMap.delete(k),
    },
    navigator: { clipboard: { async writeText() {} } },
    getComputedStyle: () => ({ getPropertyValue: () => '', backgroundColor: '' }),
    setInterval: () => 1,
    setTimeout: (fn, ms) => {
      const id = setTimeout(fn, Math.min(Number(ms) || 0, 5));
      activeTimers.push(id);
      return id;
    },
    clearTimeout: (id) => clearTimeout(id),
    URLSearchParams, Date, Math, Number, String, Boolean, Array, Set, Map, Object, JSON,
  };
  sandbox.globalThis = sandbox;

  try {
    vm.runInNewContext(scriptBody, sandbox);
    await new Promise((r) => setTimeout(r, 25));

    // Tab button badge shows count
    assert.equal(btnSkills.textContent, 'Skills (3)');

    // Click Skills tab -> disambiguates colliding names, escapes XSS in both summary and card
    elements.get('tabsBar').dispatch('click', btnSkills);
    const viHtml = elements.get('tabPanel').innerHTML;
    assert.match(viHtml, /Lượt mới nhất \(#3\): shared \(Workspace\), shared \(Global\), &lt;img src=x onerror=alert\(1\)&gt;/);
    assert.match(viHtml, /Lượt này/);
    assert.match(viHtml, /×2/);
    assert.doesNotMatch(viHtml, /<img src=x/, 'Skill name must be HTML-escaped in summary and cards');

    // No-new-skill-in-latest-turn branch (VI & EN) + pre-turn label
    sessionPayload = {
      ...basePayload,
      user_turn_count: 4,
      skills_count: 1,
      latest_turn_skills: [],
      skills: [
        {
          name: 'early-skill',
          source: 'workspace',
          count: 1,
          first_turn: 0,
          last_turn: 0,
          turns: [],
          first_step_index: 0,
          last_step_index: 0,
          first_timestamp: 0,
          last_timestamp: 0,
          in_latest_turn: false,
        },
      ],
    };
    getOrCreateEl('btnRefresh').dispatch('click');
    await new Promise((r) => setTimeout(r, 30));
    assert.equal(btnSkills.textContent, 'Skills (1)');
    assert.match(elements.get('tabPanel').innerHTML, /Lượt mới nhất \(#4\) không nạp thêm skill mới/);
    assert.match(elements.get('tabPanel').innerHTML, /Trước lượt #1/);

    elements.get('langBar').dispatch('click', btnLangEn);
    assert.match(elements.get('tabPanel').innerHTML, /Latest turn \(#4\) loaded no new skills/);
    assert.match(elements.get('tabPanel').innerHTML, /Pre-turn/);

    // Switching to a new session resets scrollTop and updates tabSkillsBtn to bare 'Skills'
    elements.get('tabPanel').scrollTop = 120;
    const SECOND_UUID = '22222222-3333-4444-8555-666666666666';
    sandbox.window.sidecar.conversationId = SECOND_UUID;
    sessionPayload = { ...basePayload, session_id: SECOND_UUID, skills_count: 0, skills: [], latest_turn_skills: [] };
    getOrCreateEl('btnRefresh').dispatch('click');
    await new Promise((r) => setTimeout(r, 30));
    assert.equal(btnSkills.textContent, 'Skills');
    assert.equal(elements.get('tabPanel').scrollTop, 0);
    assert.match(elements.get('tabPanel').innerHTML, /No custom skills loaded in this session yet/);
  } finally {
    activeTimers.forEach((id) => clearTimeout(id));
  }
});

test('GC-C01 & GC-C02: CHECKPOINT immediately clears red overload with Option A estimate and syncs exact usage on next PLANNER_RESPONSE', () => {
  // Real Antigravity /compact trace: pre-compact 377.2K -> USER_INPUT(/compact) -> SYSTEM_MESSAGE -> CHECKPOINT(DONE, in=378.9K, cache=0, out=7.1K)
  const baseSteps = [
    { step_index: 0, type: 'USER_INPUT', created_at: '2026-12-11T10:00:00Z', content: 'Start big task' },
    {
      step_index: 1,
      type: 'PLANNER_RESPONSE',
      model: 'gemini-4-neon-xhigh',
      created_at: '2026-12-11T10:00:05Z',
      input_tokens: 18_316,
      cache_read_tokens: 0,
      output_tokens: 714,
    },
    {
      step_index: 2,
      type: 'PLANNER_RESPONSE',
      model: 'gemini-4-neon-xhigh',
      created_at: '2026-12-11T10:01:00Z',
      input_tokens: 5_000,
      cache_read_tokens: 120_000,
      output_tokens: 500,
    },
    {
      step_index: 3,
      type: 'PLANNER_RESPONSE',
      model: 'gemini-4-neon-xhigh',
      created_at: '2026-12-11T10:02:00Z',
      input_tokens: 4_000,
      cache_read_tokens: 260_000,
      output_tokens: 600,
    },
    {
      step_index: 4,
      type: 'PLANNER_RESPONSE',
      model: 'gemini-4-neon-xhigh',
      created_at: '2026-12-11T10:03:00Z',
      input_tokens: 3_088,
      cache_read_tokens: 374_139,
      output_tokens: 625,
    },
    { step_index: 5, type: 'USER_INPUT', created_at: '2026-12-12T11:49:12Z', content: '/compact' },
    { step_index: 6, type: 'SYSTEM_MESSAGE', created_at: '2026-12-12T11:49:13Z', content: 'Compacting...' },
    {
      step_index: 7,
      type: 'CHECKPOINT',
      status: 'DONE',
      created_at: '2026-12-12T11:49:13Z',
      input_tokens: 378_895,
      cache_read_tokens: 0,
      output_tokens: 7_101,
      content: '<CONTEXT_SUMMARY>...</CONTEXT_SUMMARY>',
    },
  ];

  // GC-C01: Right after CHECKPOINT, before next prompt
  const pendingReport = analyzeTranscriptText(makeJsonl(baseSteps), VALID_UUID, TEST_CONFIG);
  assert.equal(pendingReport.ok, true);
  assert.equal(pendingReport.compaction_pending, true);
  assert.equal(pendingReport.compaction_count, 1);
  assert.equal(pendingReport.totals.is_estimated_context, true);
  assert.equal(pendingReport.totals.current_context, 18_316 + 7_101); // 25_417 (Base Step 1 + summary output)
  assert.equal(pendingReport.totals.base_context, 18_316);
  assert.equal(pendingReport.totals.session_growth, 7_101);
  assert.equal(pendingReport.perf_zone, 'green');
  assert.equal(pendingReport.optimum.state, 'ok');
  assert.equal(pendingReport.optimum.compaction_pending, true);
  assert.ok(pendingReport.optimum.score >= 80, `Expected high score after /compact, got ${pendingReport.optimum.score}`);
  // CHECKPOINT must NOT inflate peak_context, cache_miss_count, model_switch_count, or change last_model
  assert.equal(pendingReport.totals.peak_context, 377_227);
  assert.equal(pendingReport.cache_miss_count, 0);
  assert.equal(pendingReport.tokens_reloaded_by_miss, 0);
  assert.equal(pendingReport.model_switch_count, 0);
  assert.equal(pendingReport.last_model, 'gemini-4-neon-xhigh');
  assert.equal(pendingReport.last_compaction.step_index, 7);
  assert.equal(pendingReport.last_compaction.pre_compact_context, 377_227);
  assert.equal(pendingReport.last_compaction.summary_output_tokens, 7_101);
  assert.equal(pendingReport.last_step_timestamp, Math.floor(Date.parse('2026-12-12T11:49:13Z') / 1000));
  assert.equal(
    pendingReport.steps.some((s) => s.type === 'CHECKPOINT'),
    false,
    'CHECKPOINT must not appear in metered model steps',
  );

  // GC-C02: Next prompt arrives -> PLANNER_RESPONSE with exact post-compact context (34_327)
  const afterNextTurn = [
    ...baseSteps,
    { step_index: 8, type: 'USER_INPUT', created_at: '2026-12-12T11:50:36Z', content: 'Continue work' },
    {
      step_index: 9,
      type: 'PLANNER_RESPONSE',
      model: 'gemini-4-neon-xhigh',
      created_at: '2026-12-12T11:50:37Z',
      input_tokens: 34_327,
      cache_read_tokens: 0,
      output_tokens: 863,
    },
  ];
  const syncedReport = analyzeTranscriptText(makeJsonl(afterNextTurn), VALID_UUID, TEST_CONFIG);
  assert.equal(syncedReport.compaction_pending, false);
  assert.equal(syncedReport.compaction_count, 1);
  assert.equal(syncedReport.totals.is_estimated_context, false);
  assert.equal(syncedReport.totals.current_context, 34_327);
  assert.equal(syncedReport.perf_zone, 'green');
  assert.equal(syncedReport.cache_miss_count, 1);
  assert.equal(syncedReport.cache_miss_events[0].step_index, 9);
  assert.equal(syncedReport.cache_miss_events[0].cause, 'context_reset');
  assert.equal(syncedReport.tokens_reloaded_by_miss, 34_327);
});

test('GC-C03 & FM-C01..FM-C04: multiple compactions, non-DONE checkpoints, zero/missing tokens, missing model, and post-checkpoint USER_INPUT', async () => {
  const { buildHealthSummary } = await import('../skills/session-health/scripts/check_health.mjs');
  // FM-C01: RUNNING / PENDING / ERROR / CANCELED CHECKPOINT must NOT activate compaction_pending
  for (const badStatus of ['RUNNING', 'PENDING', 'ERROR', 'CANCELED']) {
    const r = analyzeTranscriptText(
      makeJsonl([
        { step_index: 0, type: 'USER_INPUT', created_at: '2026-12-12T00:00:00Z', content: 'Heavy task' },
        {
          step_index: 1,
          type: 'PLANNER_RESPONSE',
          model: 'gemini-4-neon-high',
          created_at: '2026-12-12T00:00:05Z',
          input_tokens: 320_000,
          cache_read_tokens: 0,
          output_tokens: 500,
        },
        {
          step_index: 2,
          type: 'CHECKPOINT',
          status: badStatus,
          created_at: '2026-12-12T00:01:00Z',
          input_tokens: 325_000,
          cache_read_tokens: 0,
          output_tokens: 0,
        },
      ]),
      VALID_UUID,
      TEST_CONFIG,
    );
    assert.equal(r.compaction_pending, false, `Status ${badStatus} must not trigger compaction_pending`);
    assert.equal(r.compaction_count, 0, `Status ${badStatus} must not increment compaction_count`);
    assert.equal(r.totals.current_context, 320_000, `Status ${badStatus} must keep real context`);
    assert.equal(r.perf_zone, 'red');
    assert.equal(r.cache_miss_count, 0, `Status ${badStatus} CHECKPOINT must not create false cache miss`);
  }

  // FM-C02: CHECKPOINT with missing/zero output_tokens & no prior base_context -> 0, no NaN
  const earlyZero = analyzeTranscriptText(
    makeJsonl([
      { step_index: 0, type: 'USER_INPUT', created_at: '2026-12-12T00:00:00Z', content: '/compact' },
      { step_index: 1, type: 'CHECKPOINT', status: 'DONE', created_at: '2026-12-12T00:00:01Z' },
    ]),
    VALID_UUID,
    TEST_CONFIG,
  );
  assert.equal(earlyZero.compaction_pending, true);
  assert.equal(earlyZero.compaction_count, 1);
  assert.equal(earlyZero.totals.current_context, 0);
  assert.equal(Number.isNaN(earlyZero.totals.current_context), false);
  assert.equal(Number.isNaN(earlyZero.optimum.score), false);
  assert.equal(earlyZero.perf_zone, 'green');

  // GC-C03 + FM-C03 + FM-C04: 2 compactions, missing model on CHECKPOINT, USER_INPUT + unmetered PLANNER_RESPONSE after 2nd CHECKPOINT keep pending=true
  const multi = analyzeTranscriptText(
    makeJsonl([
      { step_index: 0, type: 'USER_INPUT', created_at: '2026-12-12T01:00:00Z', content: 'Work' },
      {
        step_index: 1,
        type: 'PLANNER_RESPONSE',
        model: 'gemini-4-neon-high',
        created_at: '2026-12-12T01:00:05Z',
        input_tokens: 20_000,
        cache_read_tokens: 0,
        output_tokens: 400,
      },
      {
        step_index: 2,
        type: 'PLANNER_RESPONSE',
        model: 'gemini-4-neon-high',
        created_at: '2026-12-12T01:05:00Z',
        input_tokens: 5_000,
        cache_read_tokens: 295_000,
        output_tokens: 400,
      },
      {
        step_index: 3,
        type: 'CHECKPOINT',
        status: 'DONE',
        created_at: '2026-12-12T01:06:00Z',
        input_tokens: 310_000,
        cache_read_tokens: 0,
        output_tokens: 6_000,
      },
      { step_index: 4, type: 'USER_INPUT', created_at: '2026-12-12T01:07:00Z', content: 'Keep going' },
      {
        step_index: 5,
        type: 'PLANNER_RESPONSE',
        model: 'gemini-4-neon-high',
        created_at: '2026-12-12T01:07:05Z',
        input_tokens: 32_000,
        cache_read_tokens: 0,
        output_tokens: 600,
      },
      {
        step_index: 6,
        type: 'PLANNER_RESPONSE',
        model: 'gemini-4-neon-high',
        created_at: '2026-12-12T01:20:00Z',
        input_tokens: 10_000,
        cache_read_tokens: 310_000,
        output_tokens: 700,
      },
      {
        step_index: 7,
        type: 'CHECKPOINT',
        status: 'DONE',
        created_at: '2026-12-12T01:21:00Z',
        input_tokens: 330_000,
        cache_read_tokens: 0,
        output_tokens: 8_500,
      },
      // FM-C04: USER_INPUT and unmetered PLANNER_RESPONSE after CHECKPOINT do not clear compaction_pending
      { step_index: 8, type: 'USER_INPUT', created_at: '2026-12-12T01:21:30Z', content: 'Wait...' },
      { step_index: 9, type: 'PLANNER_RESPONSE', status: 'RUNNING', created_at: '2026-12-12T01:21:31Z' },
    ]),
    VALID_UUID,
    TEST_CONFIG,
  );
  assert.equal(multi.compaction_count, 2);
  assert.equal(multi.compaction_pending, true);
  assert.equal(multi.totals.current_context, 28_500); // 20_000 + 8_500
  assert.equal(multi.last_model, 'gemini-4-neon-high');
  assert.equal(multi.model_switch_count, 0);
  assert.equal(multi.totals.peak_context, 320_000);
  const summary = buildHealthSummary(multi);
  assert.equal(summary.compaction_pending, true);
  assert.equal(summary.compaction_count, 2);
  assert.equal(summary.is_estimated_context, true);
  assert.equal(summary.current_context, 28_500);
  assert.equal(
    summary.top_heavy_steps.some((s) => s.step_index === 3 || s.step_index === 7),
    false,
    'top_heavy_steps must never include CHECKPOINT steps',
  );
  assert.match(summary.recommendation, /\/compact/);
});

test('GC-C04, GC-C05 & FM-C05: UI auto-updates on poll after CHECKPOINT (VI/EN, Detail/Compact, custom thresholds) and clears ~ after next turn', async () => {
  const html = readFileSync(new URL('../sidecars/pulse/index.html', import.meta.url), 'utf8');
  const scriptBody = html.match(/<script>([\s\S]*?)<\/script>/i)[1];

  const makeEl = (id = '', extra = {}) => {
    const classes = new Set();
    const attrs = new Map();
    const listeners = new Map();
    return {
      id,
      hidden: false,
      disabled: false,
      open: false,
      value: '',
      textContent: '',
      innerHTML: '',
      title: '',
      scrollTop: 0,
      dataset: { ...(extra.dataset || {}) },
      style: { setProperty() {}, removeProperty() {} },
      classList: {
        add: (...c) => c.forEach((x) => classes.add(x)),
        remove: (...c) => c.forEach((x) => classes.delete(x)),
        toggle: (c, force) => (force === undefined ? (classes.has(c) ? classes.delete(c) : classes.add(c)) : (force ? classes.add(c) : classes.delete(c))),
        contains: (c) => classes.has(c),
      },
      setAttribute: (k, v) => attrs.set(k, String(v)),
      getAttribute: (k) => (attrs.has(k) ? attrs.get(k) : null),
      addEventListener: (ev, fn) => {
        if (!listeners.has(ev)) listeners.set(ev, []);
        listeners.get(ev).push(fn);
      },
      dispatch: (ev, target) => {
        for (const fn of listeners.get(ev) || []) {
          fn({
            target: target || { closest: () => null },
            preventDefault() {},
          });
        }
      },
      querySelectorAll: extra.querySelectorAll || (() => []),
      querySelector: extra.querySelector || (() => null),
      closest(sel) {
        if (sel === '[data-lang]' && this.dataset.lang) return this;
        if (sel === '[data-view-mode]' && this.dataset.viewMode) return this;
        return null;
      },
    };
  };

  const elements = new Map();
  const btnLangVi = makeEl('btnLangVi', { dataset: { lang: 'vi' } });
  const btnLangEn = makeEl('btnLangEn', { dataset: { lang: 'en' } });
  const btnViewCompact = makeEl('btnViewCompact', { dataset: { viewMode: 'compact' } });
  const btnViewDetail = makeEl('btnViewDetail', { dataset: { viewMode: 'detail' } });
  elements.set('langBar', makeEl('langBar', { querySelectorAll: () => [btnLangVi, btnLangEn] }));
  elements.set('viewModeBar', makeEl('viewModeBar', { querySelectorAll: () => [btnViewCompact, btnViewDetail] }));
  const getOrCreateEl = (id) => {
    if (!elements.has(id)) elements.set(id, makeEl(id));
    return elements.get(id);
  };

  const doc = {
    hidden: false,
    documentElement: { lang: 'vi', dataset: {}, style: { setProperty() {}, removeProperty() {} }, classList: { add() {}, remove() {}, toggle() {} } },
    body: { classList: { add() {}, remove() {}, toggle() {} } },
    getElementById: getOrCreateEl,
    querySelector: () => makeEl('q'),
    querySelectorAll: () => [],
  };

  const preCompactReport = analyzeTranscriptText(
    makeJsonl([
      { step_index: 0, type: 'USER_INPUT', created_at: '2026-12-12T00:00:00Z', content: 'Long work' },
      { step_index: 1, type: 'PLANNER_RESPONSE', model: 'gemini-4-neon-high', created_at: '2026-12-12T00:00:05Z', input_tokens: 18_700, cache_read_tokens: 0, output_tokens: 500 },
      { step_index: 2, type: 'PLANNER_RESPONSE', model: 'gemini-4-neon-high', created_at: '2026-12-12T00:01:00Z', input_tokens: 5_000, cache_read_tokens: 330_000, output_tokens: 500 },
    ]),
    VALID_UUID,
    TEST_CONFIG,
  );
  const postCompactPendingReport = analyzeTranscriptText(
    makeJsonl([
      { step_index: 0, type: 'USER_INPUT', created_at: '2026-12-12T00:00:00Z', content: 'Long work' },
      { step_index: 1, type: 'PLANNER_RESPONSE', model: 'gemini-4-neon-high', created_at: '2026-12-12T00:00:05Z', input_tokens: 18_700, cache_read_tokens: 0, output_tokens: 500 },
      { step_index: 2, type: 'PLANNER_RESPONSE', model: 'gemini-4-neon-high', created_at: '2026-12-12T00:01:00Z', input_tokens: 5_000, cache_read_tokens: 330_000, output_tokens: 500 },
      { step_index: 3, type: 'CHECKPOINT', status: 'DONE', created_at: '2026-12-12T00:02:00Z', input_tokens: 335_000, cache_read_tokens: 0, output_tokens: 7_000 },
    ]),
    VALID_UUID,
    TEST_CONFIG,
  );
  const postCompactSyncedReport = analyzeTranscriptText(
    makeJsonl([
      { step_index: 0, type: 'USER_INPUT', created_at: '2026-12-12T00:00:00Z', content: 'Long work' },
      { step_index: 1, type: 'PLANNER_RESPONSE', model: 'gemini-4-neon-high', created_at: '2026-12-12T00:00:05Z', input_tokens: 18_700, cache_read_tokens: 0, output_tokens: 500 },
      { step_index: 2, type: 'PLANNER_RESPONSE', model: 'gemini-4-neon-high', created_at: '2026-12-12T00:01:00Z', input_tokens: 5_000, cache_read_tokens: 330_000, output_tokens: 500 },
      { step_index: 3, type: 'CHECKPOINT', status: 'DONE', created_at: '2026-12-12T00:02:00Z', input_tokens: 335_000, cache_read_tokens: 0, output_tokens: 7_000 },
      { step_index: 4, type: 'USER_INPUT', created_at: '2026-12-12T00:03:00Z', content: 'Next' },
      { step_index: 5, type: 'PLANNER_RESPONSE', model: 'gemini-4-neon-high', created_at: '2026-12-12T00:03:05Z', input_tokens: 34_700, cache_read_tokens: 0, output_tokens: 600 },
    ]),
    VALID_UUID,
    TEST_CONFIG,
  );

  let activePayload = preCompactReport;
  let pollFn = null;
  const storageMap = new Map();
  const activeTimers = [];
  const sandbox = {
    window: {
      sidecar: {
        conversationId: VALID_UUID,
        async fetch(url) {
          if (url.startsWith('/api/session')) {
            return { ok: true, status: 200, async json() { return activePayload; } };
          }
          return { ok: true, status: 200, async json() { return { ok: true }; } };
        },
      },
      matchMedia: () => ({ matches: false, addEventListener() {} }),
    },
    document: doc,
    location: { search: '' },
    localStorage: {
      getItem: (k) => (storageMap.has(k) ? storageMap.get(k) : null),
      setItem: (k, v) => storageMap.set(k, String(v)),
      removeItem: (k) => storageMap.delete(k),
    },
    navigator: { clipboard: { async writeText() {} } },
    getComputedStyle: () => ({ getPropertyValue: () => '', backgroundColor: '' }),
    setInterval: (fn) => {
      pollFn = fn;
      return 1;
    },
    setTimeout: (fn, ms) => {
      const id = setTimeout(fn, Math.min(Number(ms) || 0, 5));
      activeTimers.push(id);
      return id;
    },
    clearTimeout: (id) => clearTimeout(id),
    URLSearchParams, Date, Math, Number, String, Boolean, Array, Set, Map, Object, JSON,
  };
  sandbox.globalThis = sandbox;

  try {
    vm.runInNewContext(scriptBody, sandbox);
    await new Promise((r) => setTimeout(r, 25));

    // Initial pre-compact state is red 335.0K
    assert.match(elements.get('statusHeroInfo').innerHTML, /335\.0K \/ 1\.00M/);
    assert.match(elements.get('statusHeroInfo').innerHTML, /Ngữ cảnh quá tải/);

    // GC-C04: /compact finishes -> 3s poll fires -> Detail view immediately switches to green ~25.7K
    activePayload = postCompactPendingReport;
    assert.equal(typeof pollFn, 'function');
    pollFn();
    await new Promise((r) => setTimeout(r, 25));

    assert.match(elements.get('statusHeroInfo').innerHTML, /~25\.7K \/ 1\.00M/);
    assert.match(elements.get('statusHeroInfo').innerHTML, /Đã \/compact/);
    assert.doesNotMatch(elements.get('statusHeroInfo').innerHTML, /Ngữ cảnh quá tải/);
    assert.match(elements.get('statusRing').innerHTML, /~3%/);
    assert.match(elements.get('statusBody').innerHTML, /Tạm tính sau \/compact/);

    // GC-C05: Compact view & EN language show ~25.7K + post-compact labels
    elements.get('viewModeBar').dispatch('click', btnViewCompact);
    assert.match(elements.get('compactBar').innerHTML, /~25\.7K/);
    assert.match(elements.get('compactMetaBar').innerHTML, /Đã \/compact/);

    elements.get('langBar').dispatch('click', btnLangEn);
    assert.match(elements.get('compactMetaBar').innerHTML, /Compacted/);
    assert.match(elements.get('compactBar').innerHTML, /~25\.7K/);
    elements.get('viewModeBar').dispatch('click', btnViewDetail);
    assert.match(elements.get('statusHeroInfo').innerHTML, /Compacted/);
    assert.match(elements.get('statusBody').innerHTML, /Post-\/compact estimate/);

    // FM-C05: Custom threshold (perfWarn=20K, perfCrit=100K) still classifies ~25.7K as yellow
    getOrCreateEl('inpPerfWarn').value = '20000';
    getOrCreateEl('inpPerfCrit').value = '100000';
    getOrCreateEl('btnApplyThresholds').dispatch('click');
    await new Promise((r) => setTimeout(r, 15));
    assert.match(elements.get('statusHeroInfo').innerHTML, /pill yellow/);
    assert.match(elements.get('statusHeroInfo').innerHTML, /~25\.7K \/ 1\.00M/);
    getOrCreateEl('btnResetThresholds').dispatch('click');
    await new Promise((r) => setTimeout(r, 15));

    // Next real turn arrives -> poll clears ~ and shows exact 34.7K
    activePayload = postCompactSyncedReport;
    pollFn();
    await new Promise((r) => setTimeout(r, 25));
    assert.match(elements.get('statusHeroInfo').innerHTML, /34\.7K \/ 1\.00M/);
    assert.doesNotMatch(elements.get('statusHeroInfo').innerHTML, /~34\.7K/);
    assert.doesNotMatch(elements.get('statusHeroInfo').innerHTML, /Compacted · Pending/);
  } finally {
    activeTimers.forEach((id) => clearTimeout(id));
  }
});

test('Audit regressions: moderate post-compact shrink (>=65%), yellow/red post-compact advice & EN pill, DONE+error checkpoint, and distinct checkpoint model', async () => {
  // 1. Moderate shrink (>= 65% of pre-compact): 160K -> CHECKPOINT -> 110K must sync exact 110K and classify cache miss as context_reset
  const moderateShrink = analyzeTranscriptText(
    makeJsonl([
      { step_index: 0, type: 'USER_INPUT', created_at: '2026-12-12T02:00:00Z', content: 'Moderate task' },
      {
        step_index: 1,
        type: 'PLANNER_RESPONSE',
        model: 'gemini-4-neon-high',
        created_at: '2026-12-12T02:00:05Z',
        input_tokens: 20_000,
        cache_read_tokens: 0,
        output_tokens: 400,
      },
      {
        step_index: 2,
        type: 'PLANNER_RESPONSE',
        model: 'gemini-4-neon-high',
        created_at: '2026-12-12T02:01:00Z',
        input_tokens: 5_000,
        cache_read_tokens: 155_000,
        output_tokens: 500,
      },
      {
        step_index: 3,
        type: 'CHECKPOINT',
        status: 'DONE',
        model: 'summarizer-mini', // FM-C03: distinct model on CHECKPOINT must not pollute models / last_model / model_switch_count
        created_at: '2026-12-12T02:01:30Z',
        input_tokens: 162_000,
        cache_read_tokens: 0,
        output_tokens: 7_000,
      },
      { step_index: 4, type: 'USER_INPUT', created_at: '2026-12-12T02:02:00Z', content: 'Attach large files' },
      {
        step_index: 5,
        type: 'PLANNER_RESPONSE',
        model: 'gemini-4-neon-high',
        created_at: '2026-12-12T02:02:05Z',
        input_tokens: 110_000, // 68.75% of 160K (>= 65%)
        cache_read_tokens: 0,
        output_tokens: 500,
      },
    ]),
    VALID_UUID,
    TEST_CONFIG,
  );
  assert.equal(moderateShrink.compaction_pending, false);
  assert.equal(moderateShrink.totals.current_context, 110_000);
  assert.equal(moderateShrink.cache_miss_count, 1);
  assert.equal(moderateShrink.cache_miss_events[0].cause, 'context_reset');
  assert.equal(moderateShrink.last_model, 'gemini-4-neon-high');
  assert.equal(moderateShrink.primary_model, 'gemini-4-neon-high');
  assert.equal(moderateShrink.model_switch_count, 0);
  assert.equal(moderateShrink.models.some((m) => m.model === 'summarizer-mini'), false);

  // 2. FM-C01 completion: CHECKPOINT with status='DONE' but non-empty error field must NOT activate compaction_pending
  const doneWithError = analyzeTranscriptText(
    makeJsonl([
      { step_index: 0, type: 'USER_INPUT', created_at: '2026-12-12T03:00:00Z', content: 'Task' },
      {
        step_index: 1,
        type: 'PLANNER_RESPONSE',
        model: 'gemini-4-neon-high',
        created_at: '2026-12-12T03:00:05Z',
        input_tokens: 310_000,
        cache_read_tokens: 0,
        output_tokens: 400,
      },
      {
        step_index: 2,
        type: 'CHECKPOINT',
        status: 'DONE',
        error: 'Summarizer timeout',
        created_at: '2026-12-12T03:01:00Z',
        input_tokens: 315_000,
        cache_read_tokens: 0,
        output_tokens: 0,
      },
    ]),
    VALID_UUID,
    TEST_CONFIG,
  );
  assert.equal(doneWithError.compaction_pending, false);
  assert.equal(doneWithError.compaction_count, 0);
  assert.equal(doneWithError.error_count, 1);
  assert.equal(doneWithError.totals.current_context, 310_000);

  // 3. Minor #1: CHECKPOINT with preCompact > 0 and cCurr === 0 must not emit "xuống tạm tính ~0"
  const zeroSummary = analyzeTranscriptText(
    makeJsonl([
      { step_index: 0, type: 'USER_INPUT', created_at: '2026-12-12T03:00:00Z', content: '/compact' },
      {
        step_index: 1,
        type: 'CHECKPOINT',
        status: 'DONE',
        created_at: '2026-12-12T03:00:01Z',
        input_tokens: 378_000,
        cache_read_tokens: 0,
        output_tokens: 0,
      },
    ]),
    VALID_UUID,
    TEST_CONFIG,
  );
  assert.equal(zeroSummary.compaction_pending, true);
  assert.equal(zeroSummary.totals.current_context, 0);
  assert.doesNotMatch(zeroSummary.optimum.reason, /~0/);

  // 4. Important #2: Post-/compact estimate landing in yellow or red must emit warning/overload advice and omit ' · Compacted' in EN red Health pill
  const tightConfig = { ...TEST_CONFIG, perfWarn: 20_000, perfCrit: 30_000 };
  const redPostCompact = analyzeTranscriptText(
    makeJsonl([
      { step_index: 0, type: 'USER_INPUT', created_at: '2026-12-12T04:00:00Z', content: 'Heavy base' },
      {
        step_index: 1,
        type: 'PLANNER_RESPONSE',
        model: 'claude-4-sonnet',
        created_at: '2026-12-12T04:00:05Z',
        input_tokens: 25_000,
        cache_read_tokens: 0,
        output_tokens: 500,
      },
      {
        step_index: 2,
        type: 'CHECKPOINT',
        status: 'DONE',
        created_at: '2026-12-12T04:01:00Z',
        input_tokens: 150_000,
        cache_read_tokens: 0,
        output_tokens: 8_000, // est = 33_000 >= perfCrit (30_000) -> red
      },
    ]),
    VALID_UUID,
    tightConfig,
  );
  assert.equal(redPostCompact.compaction_pending, true);
  assert.equal(redPostCompact.perf_zone, 'red');
  assert.equal(redPostCompact.optimum.state, 'new');
  assert.match(redPostCompact.optimum.perf_advice, /quá tải/i);
  assert.match(redPostCompact.optimum.perf_advice, /Handoff/i);

  const yellowPostCompact = analyzeTranscriptText(
    makeJsonl([
      { step_index: 0, type: 'USER_INPUT', created_at: '2026-12-12T04:00:00Z', content: 'Medium base' },
      {
        step_index: 1,
        type: 'PLANNER_RESPONSE',
        model: 'claude-4-sonnet',
        created_at: '2026-12-12T04:00:05Z',
        input_tokens: 18_000,
        cache_read_tokens: 0,
        output_tokens: 500,
      },
      {
        step_index: 2,
        type: 'CHECKPOINT',
        status: 'DONE',
        created_at: '2026-12-12T04:01:00Z',
        input_tokens: 120_000,
        cache_read_tokens: 0,
        output_tokens: 5_000, // est = 23_000 in [20_000, 30_000) -> yellow
      },
    ]),
    VALID_UUID,
    tightConfig,
  );
  assert.equal(yellowPostCompact.perf_zone, 'yellow');
  assert.match(yellowPostCompact.optimum.perf_advice, /mức cao/i);
  assert.doesNotMatch(yellowPostCompact.optimum.perf_advice, /cân nhắc \/compact/i);

  // Verify EN UI omits ' · Compacted' on red Health pill and avoids double-/compact advice on yellow
  const html = readFileSync(new URL('../sidecars/pulse/index.html', import.meta.url), 'utf8');
  const scriptBody = html.match(/<script>([\s\S]*?)<\/script>/i)[1];
  const elements = new Map();
  const makeEl = (id = '', extra = {}) => {
    const classes = new Set();
    const listeners = new Map();
    return {
      id,
      hidden: false,
      disabled: false,
      open: false,
      value: '',
      textContent: '',
      innerHTML: '',
      title: '',
      scrollTop: 0,
      dataset: { ...(extra.dataset || {}) },
      style: { setProperty() {}, removeProperty() {} },
      classList: {
        add: (...c) => c.forEach((x) => classes.add(x)),
        remove: (...c) => c.forEach((x) => classes.delete(x)),
        toggle: (c, force) => (force === undefined ? (classes.has(c) ? classes.delete(c) : classes.add(c)) : (force ? classes.add(c) : classes.delete(c))),
        contains: (c) => classes.has(c),
      },
      setAttribute() {},
      getAttribute: () => null,
      addEventListener: (ev, fn) => {
        if (!listeners.has(ev)) listeners.set(ev, []);
        listeners.get(ev).push(fn);
      },
      dispatch: (ev, target) => {
        for (const fn of listeners.get(ev) || []) fn({ target: target || { closest: () => null }, preventDefault() {} });
      },
      querySelectorAll: extra.querySelectorAll || (() => []),
      querySelector: () => null,
      closest: () => null,
    };
  };
  const getOrCreateEl = (id) => {
    if (!elements.has(id)) elements.set(id, makeEl(id));
    return elements.get(id);
  };
  const activeTimers = [];
  const sandbox = {
    window: {
      sidecar: {
        conversationId: VALID_UUID,
        async fetch(url) {
          if (url.startsWith('/api/session')) {
            return { ok: true, status: 200, async json() { return { ...redPostCompact, default_lang: 'en' }; } };
          }
          return { ok: true, status: 200, async json() { return { ok: true }; } };
        },
      },
      matchMedia: () => ({ matches: false, addEventListener() {} }),
    },
    document: {
      hidden: false,
      documentElement: { lang: 'en', dataset: {}, style: { setProperty() {}, removeProperty() {} }, classList: { add() {}, remove() {}, toggle() {} } },
      body: { classList: { add() {}, remove() {}, toggle() {} } },
      getElementById: getOrCreateEl,
      querySelector: () => makeEl('q'),
      querySelectorAll: () => [],
    },
    location: { search: '' },
    localStorage: { getItem: () => null, setItem() {}, removeItem() {} },
    navigator: { clipboard: { async writeText() {} } },
    getComputedStyle: () => ({ getPropertyValue: () => '', backgroundColor: '' }),
    setInterval: () => 1,
    setTimeout: (fn, ms) => {
      const id = setTimeout(fn, Math.min(Number(ms) || 0, 5));
      activeTimers.push(id);
      return id;
    },
    clearTimeout: (id) => clearTimeout(id),
    URLSearchParams, Date, Math, Number, String, Boolean, Array, Set, Map, Object, JSON,
  };
  sandbox.globalThis = sandbox;
  try {
    vm.runInNewContext(scriptBody, sandbox);
    await new Promise((r) => setTimeout(r, 25));
    assert.match(elements.get('statusHeroInfo').innerHTML, /Health: \d+\/100<\/span>/);
    assert.doesNotMatch(elements.get('statusHeroInfo').innerHTML, /· Compacted/);
    assert.match(elements.get('statusBody').innerHTML, /still overloaded/);
  } finally {
    activeTimers.forEach((id) => clearTimeout(id));
  }
});

test('GC-V1..V3 & FM-V1..V2: Voice turn extraction cleans <voice_instructions>/<talker_agent_context>, flags is_voice, and preserves normal prose', () => {
  // GC-V1: Initial voice turn with <voice_instructions> + <talker_agent_context> + audio media
  const turn1Content = [
    '<USER_REQUEST>',
    '<voice_instructions>',
    'With <talker_agent_context>, a live voice handles casual chat, sends tasks here, and speaks your reply.',
    '</voice_instructions>',
    '<talker_agent_context>',
    '[2026-12-12T23:33:13-08:00] user: "Gần đây đang rầm rộ về podcast của Lauren Tan."',
    '[2026-12-12T23:33:18-08:00] talker: "Để cập nhật thông tin về hiện tượng này,"',
    '</talker_agent_context>',
    '</USER_REQUEST>',
    '<ADDITIONAL_METADATA>',
    'The user has uploaded 1 audio file(s).',
    '</ADDITIONAL_METADATA>',
  ].join('\n');

  // GC-V2: Multi-utterance voice turn with interleaved talker lines & consecutive duplicate line
  const turn2Content = [
    '<USER_REQUEST>',
    '<talker_agent_context>',
    '[2026-12-12T23:43:58-08:00] talker: "Mình đã tinh chỉnh xong skill."',
    '[2026-12-12T23:45:26-08:00] user: "Những thứ bạn vừa lược bỏ ra"',
    'user: "Những thứ bạn vừa lược bỏ ra"',
    '[2026-12-12T23:45:29-08:00] talker: "Mình đã bỏ các quy trình nhóm-"',
    '[2026-12-12T23:45:29-08:00] user: "Để cho skill gọn thì đẩy đi đâu?"',
    '[2026-12-12T23:45:40-08:00] talker: "Để giữ nguyên tắc gọn..."',
    '</talker_agent_context>',
    '</USER_REQUEST>',
  ].join('\n');

  // GC-V3: Regular text turn mentioning <voice_instructions> & <talker_agent_context> in prose
  const turn3Content = '<USER_REQUEST>\nTại sao thẻ <voice_instructions> và <talker_agent_context> lại xuất hiện trong log?\n</USER_REQUEST>';

  // FM-V1: <talker_agent_context> with ONLY talker lines (no user utterances)
  const turn4Content = [
    '<USER_REQUEST>',
    '<talker_agent_context>',
    '[2026-12-12T23:46:00-08:00] talker: "Mình đang nghe đây bạn ơi."',
    '</talker_agent_context>',
    '</USER_REQUEST>',
  ].join('\n');

  // FM-V2: Audio media attached without <talker_agent_context>
  const turn5Content = '<USER_REQUEST>\nNghe giúp mình đoạn audio này nhé\n</USER_REQUEST>';

  const report = analyzeTranscriptText(
    makeJsonl([
      {
        step_index: 0,
        type: 'USER_INPUT',
        created_at: '2026-12-13T07:33:18Z',
        content: turn1Content,
        media: [{ mime_type: 'audio/wav', uri: 'C:/tmp/a.wav' }],
      },
      {
        step_index: 1,
        type: 'PLANNER_RESPONSE',
        model: 'gemini-4-neon-high',
        created_at: '2026-12-13T07:33:20Z',
        input_tokens: 18_400,
        cache_read_tokens: 0,
        output_tokens: 500,
      },
      {
        step_index: 2,
        type: 'USER_INPUT',
        created_at: '2026-12-13T07:45:41Z',
        content: turn2Content,
        media: [{ mime_type: 'audio/wav', uri: 'C:/tmp/b.wav' }],
      },
      {
        step_index: 3,
        type: 'PLANNER_RESPONSE',
        model: 'gemini-4-neon-high',
        created_at: '2026-12-13T07:45:42Z',
        input_tokens: 2_500,
        cache_read_tokens: 18_400,
        output_tokens: 600,
      },
      {
        step_index: 4,
        type: 'USER_INPUT',
        created_at: '2026-12-13T07:46:00Z',
        content: turn3Content,
      },
      {
        step_index: 5,
        type: 'USER_INPUT',
        created_at: '2026-12-13T07:46:10Z',
        content: turn4Content,
      },
      {
        step_index: 6,
        type: 'USER_INPUT',
        created_at: '2026-12-13T07:46:20Z',
        content: turn5Content,
        media: [{ mime_type: 'audio/wav', uri: 'C:/tmp/c.wav' }],
      },
    ]),
    VALID_UUID,
    TEST_CONFIG,
  );

  assert.equal(report.ok, true);
  assert.equal(report.turns.length, 5);

  // GC-V1 assertions
  assert.equal(report.title, 'Gần đây đang rầm rộ về podcast của Lauren Tan.');
  assert.doesNotMatch(report.title, /<voice_instructions>|<talker_agent_context>/i);
  assert.equal(report.turns[0].text, 'Gần đây đang rầm rộ về podcast của Lauren Tan.');
  assert.equal(report.turns[0].is_voice, true);

  // GC-V2 assertions
  assert.equal(report.turns[1].text, 'Những thứ bạn vừa lược bỏ ra · Để cho skill gọn thì đẩy đi đâu?');
  assert.doesNotMatch(report.turns[1].text, /tinh chỉnh xong|quy trình nhóm|nguyên tắc gọn/i);
  assert.equal(report.turns[1].is_voice, true);

  // GC-V3 assertions
  assert.equal(
    report.turns[2].text,
    'Tại sao thẻ <voice_instructions> và <talker_agent_context> lại xuất hiện trong log?',
  );
  assert.equal(report.turns[2].is_voice, false);

  // FM-V1 assertions
  assert.equal(report.turns[3].text, '[Voice]');
  assert.equal(report.turns[3].is_voice, true);

  // FM-V2 assertions
  assert.equal(report.turns[4].text, 'Nghe giúp mình đoạn audio này nhé');
  assert.equal(report.turns[4].is_voice, true);
});

test('Voice audit regressions: prose starting with XML tag, <voice_instructions> mentioning <talker_agent_context>, empty audio turn, and fetchConversationTitle raw XML guard', async () => {
  const report = analyzeTranscriptText(
    makeJsonl([
      // Prose starting directly with <talker_agent_context> -> must stay normal text, is_voice: false
      { step_index: 0, type: 'USER_INPUT', created_at: '2026-12-13T08:00:00Z', content: '<USER_REQUEST>\n<talker_agent_context> là thẻ gì vậy?\n</USER_REQUEST>' },
      // Prose starting with <voice_instructions> mentioning <talker_agent_context> without closing block -> normal text
      { step_index: 1, type: 'USER_INPUT', created_at: '2026-12-13T08:00:10Z', content: '<USER_REQUEST>\n<voice_instructions> và <talker_agent_context> hoạt động sao?\n</USER_REQUEST>' },
      // Unclosed <USER_REQUEST> with <voice_instructions> mentioning <talker_agent_context> + real <talker_agent_context> + trailing <ADDITIONAL_METADATA>
      {
        step_index: 2,
        type: 'USER_INPUT',
        created_at: '2026-12-13T08:00:20Z',
        content: [
          '<voice_instructions>',
          'With <talker_agent_context>, handle chat. Example:',
          'user: "LEAKED_EXAMPLE"',
          '</voice_instructions>',
          '<talker_agent_context>',
          '[2026-12-13T00:00:20-08:00] user: "Real speech"',
          '</talker_agent_context>',
          '<ADDITIONAL_METADATA>meta</ADDITIONAL_METADATA>',
        ].join('\n'),
      },
      // <voice_instructions> followed by plain typed text (no <talker_agent_context>)
      {
        step_index: 3,
        type: 'USER_INPUT',
        created_at: '2026-12-13T08:00:30Z',
        content: '<USER_REQUEST>\n<voice_instructions>With <talker_agent_context> rules</voice_instructions>\nKiểm tra config.json\n</USER_REQUEST>',
      },
      // Empty content + audio/wav media (with leading whitespace in mime_type) -> '[Voice]', is_voice: true
      {
        step_index: 4,
        type: 'USER_INPUT',
        created_at: '2026-12-13T08:00:40Z',
        content: '',
        media: [{ mime_type: ' audio/wav ', uri: 'C:/tmp/empty.wav' }],
      },
    ]),
    VALID_UUID,
    TEST_CONFIG,
  );

  assert.equal(report.turns[0].text, '<talker_agent_context> là thẻ gì vậy?');
  assert.equal(report.turns[0].is_voice, false);

  assert.equal(report.turns[1].text, '<voice_instructions> và <talker_agent_context> hoạt động sao?');
  assert.equal(report.turns[1].is_voice, false);

  assert.equal(report.turns[2].text, 'Real speech');
  assert.doesNotMatch(report.turns[2].text, /LEAKED_EXAMPLE|<\/voice_instructions>/);
  assert.equal(report.turns[2].is_voice, true);

  assert.equal(report.turns[3].text, 'Kiểm tra config.json');
  assert.equal(report.turns[3].is_voice, true);

  assert.equal(report.turns[4].text, '[Voice]');
  assert.equal(report.turns[4].is_voice, true);

  // fetchConversationTitle must reject raw voice XML in both annotations.title and state.summary
  const fakeEnv = { ANTIGRAVITY_LS_ADDRESS: '127.0.0.1:5387', ANTIGRAVITY_CSRF_TOKEN: 'tok' };
  const makeFetch = (payload) => async () => ({ ok: true, async json() { return payload; } });

  assert.equal(
    await fetchConversationTitle(VALID_UUID, {
      env: fakeEnv,
      fetchImpl: makeFetch({ state: { summary: '<voice_instructions>' } }),
    }),
    null,
  );
  assert.equal(
    await fetchConversationTitle(VALID_UUID, {
      env: fakeEnv,
      fetchImpl: makeFetch({ state: { summary: '<USER_REQUEST>\n<voice_instructions>raw</voice_instructions>' } }),
    }),
    null,
  );
  assert.equal(
    await fetchConversationTitle(VALID_UUID, {
      env: fakeEnv,
      fetchImpl: makeFetch({ annotations: { title: '<talker_agent_context>raw' }, state: { summary: 'Clean summary' } }),
    }),
    'Clean summary',
  );
  assert.equal(
    await fetchConversationTitle(VALID_UUID, {
      env: fakeEnv,
      fetchImpl: makeFetch({ annotations: { title: 'Podcast Của Lauren Tan' }, state: { summary: '<voice_instructions>' } }),
    }),
    'Podcast Của Lauren Tan',
  );
});

test('GC-CS1, GC-CS2 & FM-CS (Compact Skills Tab + Voice UI Badges + Poll/Scroll/XSS/i18n)', async () => {
  const html = readFileSync(new URL('../sidecars/pulse/index.html', import.meta.url), 'utf8');
  const scriptBody = html.match(/<script>([\s\S]*?)<\/script>/i)[1];

  // CSS & HTML structure contracts (Edge Case #5: narrow panel safety)
  assert.match(html, /id="compactTabsBar"/);
  assert.match(html, /id="compactTabOverviewBtn"/);
  assert.match(html, /id="compactTabSkillsBtn"/);
  assert.match(html, /id="compactSkillsPanel"/);
  assert.match(html, /\.compact-tabs\b/);
  assert.match(html, /\.compact-skills-panel\b/);
  assert.match(html, /\.voice-pill\b/);
  assert.match(html, /\.tag\.tag-voice\b/);

  const makeEl = (id = '', extra = {}) => {
    const classes = new Set(extra.classes || []);
    const attrs = new Map();
    const listeners = new Map();
    const el = {
      id,
      hidden: Boolean(extra.hidden),
      disabled: false,
      open: false,
      value: '',
      textContent: extra.textContent || '',
      innerHTML: '',
      title: '',
      scrollTop: 0,
      dataset: { ...(extra.dataset || {}) },
      style: { setProperty() {}, removeProperty() {} },
      classList: {
        add: (...c) => c.forEach((x) => classes.add(x)),
        remove: (...c) => c.forEach((x) => classes.delete(x)),
        toggle: (c, force) => (force === undefined ? (classes.has(c) ? classes.delete(c) : classes.add(c)) : (force ? classes.add(c) : classes.delete(c))),
        contains: (c) => classes.has(c),
      },
      setAttribute: (k, v) => attrs.set(k, String(v)),
      getAttribute: (k) => (attrs.has(k) ? attrs.get(k) : null),
      addEventListener: (ev, fn) => {
        if (!listeners.has(ev)) listeners.set(ev, []);
        listeners.get(ev).push(fn);
      },
      dispatch: (ev, target) => {
        for (const fn of listeners.get(ev) || []) {
          fn({ target: target || el, preventDefault() {} });
        }
      },
      querySelectorAll: extra.querySelectorAll || (() => []),
      querySelector: extra.querySelector || (() => null),
      closest(sel) {
        if (sel === '[data-compact-tab]' && this.dataset.compactTab) return this;
        if (sel === '.tab-btn' && (this.dataset.tab || this.dataset.compactTab)) return this;
        if (sel === '[data-lang]' && this.dataset.lang) return this;
        if (sel === '[data-view-mode]' && this.dataset.viewMode) return this;
        return null;
      },
    };
    return el;
  };

  const elements = new Map();
  const btnLangVi = makeEl('btnLangVi', { dataset: { lang: 'vi' } });
  const btnLangEn = makeEl('btnLangEn', { dataset: { lang: 'en' } });
  const btnViewCompact = makeEl('btnViewCompact', { dataset: { viewMode: 'compact' } });
  const btnViewDetail = makeEl('btnViewDetail', { dataset: { viewMode: 'detail' } });
  const compactTabOverviewBtn = makeEl('compactTabOverviewBtn', { dataset: { compactTab: 'overview' }, classes: ['tab-btn', 'active'] });
  const compactTabSkillsBtn = makeEl('compactTabSkillsBtn', { dataset: { compactTab: 'skills' }, classes: ['tab-btn'] });
  const detailTabStepsBtn = makeEl('detailTabStepsBtn', { dataset: { tab: 'steps' }, classes: ['tab-btn', 'active'] });
  const detailTabTurnsBtn = makeEl('detailTabTurnsBtn', { dataset: { tab: 'turns' }, classes: ['tab-btn'] });
  const tabSkillsBtn = makeEl('tabSkillsBtn', { dataset: { tab: 'skills' }, classes: ['tab-btn'] });

  elements.set('langBar', makeEl('langBar', { querySelectorAll: () => [btnLangVi, btnLangEn] }));
  elements.set('viewModeBar', makeEl('viewModeBar', { querySelectorAll: () => [btnViewCompact, btnViewDetail] }));
  elements.set('compactTabOverviewBtn', compactTabOverviewBtn);
  elements.set('compactTabSkillsBtn', compactTabSkillsBtn);
  elements.set('compactTabsBar', makeEl('compactTabsBar', { querySelectorAll: () => [compactTabOverviewBtn, compactTabSkillsBtn] }));
  elements.set('compactSkillsPanel', makeEl('compactSkillsPanel', { hidden: true }));
  elements.set('tabSkillsBtn', tabSkillsBtn);
  elements.set('tabsBar', makeEl('tabsBar', { querySelectorAll: () => [detailTabStepsBtn, detailTabTurnsBtn, tabSkillsBtn] }));

  const getOrCreateEl = (id) => {
    if (!elements.has(id)) elements.set(id, makeEl(id));
    return elements.get(id);
  };

  const sessionAId = VALID_UUID;
  const sessionBId = '22222222-3333-4444-8555-666666666666';

  const payloadWithSkillsAndVoice = {
    ok: true,
    default_lang: 'vi',
    session_id: sessionAId,
    title: 'Voice + Skills Session',
    title_source: 'api',
    primary_model: 'gemini-4-neon-high',
    last_model: 'gemini-4-neon-high',
    models: [{ model: 'gemini-4-neon-high' }],
    context_window: 1_000_000,
    ctx_window_pct: 7.7,
    perf_warn: 150_000,
    perf_crit: 300_000,
    user_turn_count: 2,
    model_step_count: 4,
    tool_call_count: 6,
    error_count: 0,
    cache_miss_count: 0,
    tokens_reloaded_by_miss: 0,
    model_switch_count: 0,
    cache_miss_events: [],
    totals: {
      base_context: 18_400,
      current_context: 76_600,
      session_growth: 58_200,
      cache_hit_pct: 80.5,
      tokens_saved_by_cache: 120_000,
    },
    optimum: { score: 88, state: 'ok', label: 'Tiếp tục', reason: '' },
    token_trend: { trend_state: 'flat', trend_label: 'Đi ngang', mean_tokens: 40_000 },
    steps: [
      { step_index: 1, turn_index: 1, has_usage: true, input_tokens: 20_000, uncached_input_tokens: 20_000, cached_tokens: 0, output_tokens: 500, delta_context: 20_000, cache_hit_rate: 0, model: 'gemini-4-neon-high', tool_details: [] },
      { step_index: 3, turn_index: 2, has_usage: true, input_tokens: 76_600, uncached_input_tokens: 6_600, cached_tokens: 70_000, output_tokens: 800, delta_context: 56_600, cache_hit_rate: 91.4, model: 'gemini-4-neon-high', tool_details: [] },
    ],
    turns: [
      { turn_index: 1, step_index: 0, step_count: 1, tool_calls: 2, uncached_input_tokens: 20_000, cached_tokens: 0, output_tokens: 500, total_tokens: 20_500, text: 'Kiểm tra <script>alert(1)</script> qua voice', is_voice: true },
      { turn_index: 2, step_index: 2, step_count: 1, tool_calls: 4, uncached_input_tokens: 6_600, cached_tokens: 70_000, output_tokens: 800, total_tokens: 77_400, text: 'Gõ phím bình thường', is_voice: false },
    ],
    tools: [{ name: 'read_file', count: 3 }],
    skills_count: 3,
    latest_turn_skills: ['ba-vibe-builder'],
    skills: [
      { name: 'ba-vibe-builder', source: 'workspace', count: 1, turns: [2], first_step_index: 3, last_step_index: 3, last_timestamp: 1765611000, in_latest_turn: true },
      { name: 'doubt-driven-development', source: 'workspace', count: 2, turns: [1], first_step_index: 1, last_step_index: 1, last_timestamp: 1765610500, in_latest_turn: false },
      { name: '<img src=x onerror=alert(9)>', source: 'global', count: 1, turns: [1], first_step_index: 1, last_step_index: 1, last_timestamp: 1765610400, in_latest_turn: false },
    ],
  };

  const payloadEmptySkills = {
    ...payloadWithSkillsAndVoice,
    session_id: sessionBId,
    title: 'Fresh Empty Skills Session',
    skills_count: 0,
    latest_turn_skills: [],
    skills: [],
  };

  let currentCid = sessionAId;
  let activePayload = payloadWithSkillsAndVoice;
  let pollFn = null;
  const activeTimers = [];
  const storageMap = new Map();
  const sandbox = {
    window: {
      sidecar: {
        get conversationId() { return currentCid; },
        async fetch(url) {
          if (url.startsWith('/api/session')) {
            return { ok: true, status: 200, async json() { return activePayload; } };
          }
          return { ok: true, status: 200, async json() { return { ok: true }; } };
        },
      },
      matchMedia: () => ({ matches: false, addEventListener() {} }),
    },
    document: {
      hidden: false,
      documentElement: { lang: 'vi', dataset: {}, style: { setProperty() {}, removeProperty() {} }, classList: { add() {}, remove() {}, toggle() {} } },
      body: { classList: { add() {}, remove() {}, toggle() {} } },
      getElementById: getOrCreateEl,
      querySelector: () => makeEl('q'),
      querySelectorAll: () => [],
    },
    location: { search: '' },
    localStorage: {
      getItem: (k) => (storageMap.has(k) ? storageMap.get(k) : null),
      setItem: (k, v) => storageMap.set(k, String(v)),
      removeItem: (k) => storageMap.delete(k),
    },
    navigator: { clipboard: { async writeText() {} } },
    getComputedStyle: () => ({ getPropertyValue: () => '', backgroundColor: '' }),
    setInterval: (fn) => { pollFn = fn; return 1; },
    setTimeout: (fn, ms) => {
      const id = setTimeout(fn, Math.min(Number(ms) || 0, 5));
      activeTimers.push(id);
      return id;
    },
    clearTimeout: (id) => clearTimeout(id),
    URLSearchParams, Date, Math, Number, String, Boolean, Array, Set, Map, Object, JSON,
  };
  sandbox.globalThis = sandbox;

  try {
    vm.runInNewContext(scriptBody, sandbox);
    await new Promise((r) => setTimeout(r, 25));

    // Default compact tab is overview; tabs show Tổng quan & Skills (3)
    assert.equal(compactTabOverviewBtn.textContent, 'Tổng quan');
    assert.equal(compactTabSkillsBtn.textContent, 'Skills (3)');
    assert.equal(elements.get('compactCols').hidden, false);
    assert.equal(elements.get('compactSkillsPanel').hidden, true);

    // Voice badge in Compact Top 3 + XSS escaping
    assert.match(elements.get('compactCols').innerHTML, /voice-pill[^>]*>Voice<\/span>/);
    assert.doesNotMatch(elements.get('compactCols').innerHTML, /<script\b/i);
    assert.match(elements.get('compactCols').innerHTML, /&lt;script&gt;alert\(1\)&lt;\/script&gt;/);

    // GC-CS1: Click Skills tab in Compact view -> hides compactCols, shows compactSkillsPanel, keeps compactBar intact
    elements.get('compactTabsBar').dispatch('click', compactTabSkillsBtn);
    assert.equal(elements.get('compactCols').hidden, true);
    assert.equal(elements.get('compactSkillsPanel').hidden, false);
    assert.equal(compactTabSkillsBtn.classList.contains('active'), true);
    assert.equal(compactTabOverviewBtn.classList.contains('active'), false);
    assert.match(elements.get('compactBar').innerHTML, /76\.6K/);
    assert.match(elements.get('compactSkillsPanel').innerHTML, /ba-vibe-builder/);
    assert.match(elements.get('compactSkillsPanel').innerHTML, /Lượt này/);
    assert.match(elements.get('compactSkillsPanel').innerHTML, /Workspace/);
    assert.match(elements.get('compactSkillsPanel').innerHTML, /Global/);
    assert.doesNotMatch(elements.get('compactSkillsPanel').innerHTML, /<img\b/i, 'XSS skill name must be escaped');

    // FM-CS-Poll (Edge Case #4): Auto-poll 3s updates data while preserving compact Skills tab & scrollTop
    elements.get('compactSkillsPanel').scrollTop = 48;
    activePayload = {
      ...payloadWithSkillsAndVoice,
      totals: { ...payloadWithSkillsAndVoice.totals, current_context: 80_100 },
    };
    pollFn();
    await new Promise((r) => setTimeout(r, 25));
    assert.equal(elements.get('compactSkillsPanel').hidden, false, 'Poll must not reset Compact tab back to overview');
    assert.equal(elements.get('compactCols').hidden, true);
    assert.equal(elements.get('compactSkillsPanel').scrollTop, 48, 'Poll must preserve Compact Skills scrollTop');
    assert.match(elements.get('compactBar').innerHTML, /80\.1K/);

    // Bilingual EN check
    elements.get('langBar').dispatch('click', btnLangEn);
    assert.equal(compactTabOverviewBtn.textContent, 'Overview');
    assert.equal(compactTabSkillsBtn.textContent, 'Skills (3)');
    assert.match(elements.get('compactSkillsPanel').innerHTML, /This turn/);

    // Voice badge in Detail Turns tab + non-voice turn has no Voice badge
    elements.get('viewModeBar').dispatch('click', btnViewDetail);
    elements.get('tabsBar').dispatch('click', detailTabTurnsBtn);
    const turnsHtml = elements.get('tabPanel').innerHTML;
    assert.match(turnsHtml, /tag-voice[^>]*>Voice<\/span>/);
    assert.equal((turnsHtml.match(/tag-voice/g) || []).length, 1, 'Only voice turns get tag-voice');
    assert.doesNotMatch(turnsHtml, /<script\b/i);

    // GC-CS2: Switching to a fresh session with 0 skills updates badge to "Skills", shows empty state, resets scroll
    elements.get('viewModeBar').dispatch('click', btnViewCompact);
    currentCid = sessionBId;
    activePayload = payloadEmptySkills;
    pollFn();
    await new Promise((r) => setTimeout(r, 25));
    assert.equal(compactTabSkillsBtn.textContent, 'Skills');
    assert.match(elements.get('compactSkillsPanel').innerHTML, /No custom skills loaded/i);
    assert.equal(elements.get('compactSkillsPanel').scrollTop, 0);
  } finally {
    activeTimers.forEach((id) => clearTimeout(id));
  }
});

// ============================================================================
// Slice 1 (Orchestrator Planner vs Executor, Runway, Compactions, Alignment)
// ============================================================================

test('GC-O1: Orchestrator phase machine splits Planner vs Executor, tracks handoffs, and preserves user turns/title', () => {
  const lines = [
    {
      step_index: 0,
      source: 'USER_EXPLICIT',
      type: 'USER_INPUT',
      status: 'DONE',
      created_at: '2026-12-21T15:00:00Z',
      content: '<USER_REQUEST>\nBuild feature X\n</USER_REQUEST>',
    },
    {
      step_index: 1,
      source: 'MODEL',
      type: 'PLANNER_RESPONSE',
      status: 'DONE',
      created_at: '2026-12-21T15:00:05Z',
      model: 'gemini-4-neon-xhigh',
      input_tokens: 20_000,
      cache_read_tokens: 0,
      output_tokens: 1_000,
      tool_calls: [{ name: 'read_file', args: { Path: 'a.mjs' } }],
    },
    {
      step_index: 2,
      source: 'MODEL',
      type: 'PLANNER_RESPONSE',
      status: 'DONE',
      created_at: '2026-12-21T15:00:20Z',
      model: 'gemini-4-neon-xhigh',
      input_tokens: 5_000,
      cache_read_tokens: 20_000,
      output_tokens: 2_000,
      tool_calls: [{ name: 'exit_plan_mode', args: { plan: 'Step 1...' } }],
    },
    {
      step_index: 3,
      source: 'MODEL',
      type: 'PLANNER_RESPONSE',
      status: 'DONE',
      created_at: '2026-12-21T15:00:25Z',
      model: 'gemini-4-hydrogen-high',
      input_tokens: 27_000,
      cache_read_tokens: 0,
      output_tokens: 500,
      tool_calls: [{ name: 'edit_file', args: { Path: 'a.mjs' } }],
    },
    {
      step_index: 4,
      source: 'MODEL',
      type: 'PLANNER_RESPONSE',
      status: 'DONE',
      created_at: '2026-12-21T15:00:35Z',
      model: 'gemini-4-hydrogen-high',
      input_tokens: 3_000,
      cache_read_tokens: 27_000,
      output_tokens: 400,
      tool_calls: [{ name: 'run_command', args: { toolSummary: 'Run tests' } }],
    },
    {
      step_index: 5,
      source: 'MODEL',
      type: 'PLANNER_RESPONSE',
      status: 'DONE',
      created_at: '2026-12-21T15:00:45Z',
      model: 'gemini-4-hydrogen-high',
      input_tokens: 2_000,
      cache_read_tokens: 30_000,
      output_tokens: 300,
    },
    {
      step_index: 6,
      source: 'SYSTEM',
      type: 'USER_INPUT',
      status: 'DONE',
      created_at: '2026-12-21T15:00:50Z',
      content: '[plan review]\nDone executing step 1.',
    },
    {
      step_index: 7,
      source: 'MODEL',
      type: 'PLANNER_RESPONSE',
      status: 'DONE',
      created_at: '2026-12-21T15:00:55Z',
      model: 'gemini-4-neon-xhigh',
      input_tokens: 8_000,
      cache_read_tokens: 25_000,
      output_tokens: 600,
    },
  ];

  const report = analyzeTranscriptText(lines.map((l) => JSON.stringify(l)).join('\n'), VALID_UUID);
  assert.equal(report.ok, true);
  assert.equal(report.user_turn_count, 1, '[plan review] must not inflate user_turn_count');
  assert.equal(report.title, 'Build feature X');

  assert.equal(report.orchestrator.enabled, true);
  assert.equal(report.orchestrator.active_phase, 'planner');
  assert.equal(report.orchestrator.handoff_count, 2);

  // Planner: steps 1, 2, 7
  const p = report.orchestrator.planner;
  assert.equal(p.steps, 3);
  assert.equal(p.model, 'gemini-4-neon-xhigh');
  assert.equal(p.input_tokens, 20_000 + 25_000 + 33_000);
  assert.equal(p.uncached_input_tokens, 33_000);
  assert.equal(p.cached_tokens, 45_000);
  assert.equal(p.output_tokens, 3_600);
  assert.equal(p.burn_tokens, 36_600);
  assert.equal(p.peak_context, 33_000);
  assert.equal(p.current_context, 33_000);
  assert.equal(p.cache_hit_pct, Math.round((45_000 / 78_000) * 1000) / 10);

  // Executor: steps 3, 4, 5
  const e = report.orchestrator.executor;
  assert.equal(e.steps, 3);
  assert.equal(e.model, 'gemini-4-hydrogen-high');
  assert.equal(e.input_tokens, 27_000 + 30_000 + 32_000);
  assert.equal(e.uncached_input_tokens, 32_000);
  assert.equal(e.cached_tokens, 57_000);
  assert.equal(e.output_tokens, 1_200);
  assert.equal(e.burn_tokens, 33_200);
  assert.equal(e.peak_context, 32_000);
  assert.equal(e.current_context, 32_000);
  assert.equal(e.cache_hit_pct, Math.round((57_000 / 89_000) * 1000) / 10);

  assert.ok(Math.abs((p.burn_share_pct + e.burn_share_pct) - 100) <= 0.2, 'burn_share_pct should sum to ~100%');

  const stepByIdx = new Map(report.steps.map((s) => [s.step_index, s]));
  assert.equal(stepByIdx.get(1).role, 'planner');
  assert.equal(stepByIdx.get(1).orchestrator_handoff, false);
  assert.equal(stepByIdx.get(2).role, 'planner');
  assert.equal(stepByIdx.get(3).role, 'executor');
  assert.equal(stepByIdx.get(3).orchestrator_handoff, true);
  assert.equal(stepByIdx.get(4).role, 'executor');
  assert.equal(stepByIdx.get(4).orchestrator_handoff, false);
  assert.equal(stepByIdx.get(7).role, 'planner');
  assert.equal(stepByIdx.get(7).orchestrator_handoff, true);

  // Live mid-execution: ends right after exit_plan_mode before Executor emits
  const midLines = lines.slice(0, 3);
  const midReport = analyzeTranscriptText(midLines.map((l) => JSON.stringify(l)).join('\n'), VALID_UUID);
  assert.equal(midReport.orchestrator.enabled, true);
  assert.equal(midReport.orchestrator.active_phase, 'executor');
});

test('GC-O2: per-role cache attribution prevents false model_switch penalties across Orchestrator handoffs', () => {
  const lines = [
    {
      step_index: 0,
      source: 'USER_EXPLICIT',
      type: 'USER_INPUT',
      created_at: '2026-12-21T15:00:00Z',
      content: '<USER_REQUEST>Plan and execute</USER_REQUEST>',
    },
    {
      step_index: 1,
      type: 'PLANNER_RESPONSE',
      created_at: '2026-12-21T15:00:05Z',
      model: 'gemini-4-neon-xhigh',
      input_tokens: 80_000,
      cache_read_tokens: 0,
      output_tokens: 1_500,
      tool_calls: [{ name: 'exit_plan_mode', args: { plan: 'Go' } }],
    },
    {
      step_index: 2,
      type: 'PLANNER_RESPONSE',
      created_at: '2026-12-21T15:00:10Z',
      model: 'gemini-4-hydrogen-high',
      input_tokens: 82_000,
      cache_read_tokens: 0,
      output_tokens: 400,
    },
    {
      step_index: 3,
      type: 'PLANNER_RESPONSE',
      created_at: '2026-12-21T15:00:20Z',
      model: 'gemini-4-hydrogen-high',
      input_tokens: 4_000,
      cache_read_tokens: 81_000,
      output_tokens: 400,
    },
    {
      step_index: 4,
      type: 'PLANNER_RESPONSE',
      created_at: '2026-12-21T15:00:30Z',
      model: 'gemini-4-hydrogen-high',
      input_tokens: 4_000,
      cache_read_tokens: 84_000,
      output_tokens: 300,
    },
    {
      step_index: 5,
      source: 'SYSTEM',
      type: 'USER_INPUT',
      created_at: '2026-12-21T15:00:35Z',
      content: '[plan review]\nReady for review',
    },
    {
      step_index: 6,
      type: 'PLANNER_RESPONSE',
      created_at: '2026-12-21T15:00:40Z',
      model: 'gemini-4-neon-xhigh',
      input_tokens: 7_000,
      cache_read_tokens: 85_000,
      output_tokens: 800,
    },
  ];
  const report = analyzeTranscriptText(lines.map((l) => JSON.stringify(l)).join('\n'), VALID_UUID);
  assert.equal(report.model_switch_count, 0);
  assert.equal(report.cache_miss_count, 0);
  assert.equal(report.cache_miss_events.length, 0);
  assert.ok(report.optimum.score >= 70, `Expected healthy score >= 70, got ${report.optimum.score}`);
  assert.equal(report.orchestrator.planner.cache_hit_pct, Math.round((85_000 / 172_000) * 1000) / 10);
  assert.equal(report.orchestrator.executor.cache_hit_pct, Math.round((165_000 / 255_000) * 1000) / 10);

  // Genuine idle_timeout INSIDE Planner role is still caught
  const idleLines = [
    ...lines,
    {
      step_index: 7,
      source: 'USER_EXPLICIT',
      type: 'USER_INPUT',
      created_at: '2026-12-21T15:10:00Z',
      content: '<USER_REQUEST>Next step after break</USER_REQUEST>',
    },
    {
      step_index: 8,
      type: 'PLANNER_RESPONSE',
      created_at: '2026-12-21T15:10:05Z',
      model: 'gemini-4-neon-xhigh',
      input_tokens: 93_000,
      cache_read_tokens: 0,
      output_tokens: 500,
    },
  ];
  const idleReport = analyzeTranscriptText(idleLines.map((l) => JSON.stringify(l)).join('\n'), VALID_UUID);
  assert.equal(idleReport.cache_miss_count, 1);
  assert.equal(idleReport.cache_miss_events[0].cause, 'idle_timeout');
  assert.equal(idleReport.model_switch_count, 0);

  // Genuine model switch INSIDE Planner role is still caught
  const switchLines = [
    ...lines,
    {
      step_index: 7,
      source: 'USER_EXPLICIT',
      type: 'USER_INPUT',
      created_at: '2026-12-21T15:01:00Z',
      content: '<USER_REQUEST>Switch planner model</USER_REQUEST>',
    },
    {
      step_index: 8,
      type: 'PLANNER_RESPONSE',
      created_at: '2026-12-21T15:01:05Z',
      model: 'gemini-4-carbon-high',
      input_tokens: 93_000,
      cache_read_tokens: 0,
      output_tokens: 500,
    },
  ];
  const switchReport = analyzeTranscriptText(switchLines.map((l) => JSON.stringify(l)).join('\n'), VALID_UUID);
  assert.equal(switchReport.model_switch_count, 1);
  assert.equal(switchReport.cache_miss_count, 1);
  assert.equal(switchReport.cache_miss_events[0].cause, 'model_switch');
});

test('GC-O3 & FM-O3: single-model session and normal user prompt mentioning [plan review] keep orchestrator disabled', () => {
  const lines = [
    {
      step_index: 0,
      source: 'USER_EXPLICIT',
      type: 'USER_INPUT',
      created_at: '2026-12-21T15:00:00Z',
      content: '<USER_REQUEST>\nWhy does [plan review] appear in docs?\n</USER_REQUEST>',
    },
    {
      step_index: 1,
      type: 'PLANNER_RESPONSE',
      created_at: '2026-12-21T15:00:05Z',
      model: 'gemini-4-neon-xhigh',
      input_tokens: 30_000,
      cache_read_tokens: 0,
      output_tokens: 400,
    },
    {
      step_index: 2,
      source: 'USER_EXPLICIT',
      type: 'USER_INPUT',
      created_at: '2026-12-21T15:00:20Z',
      content: '[plan review] literally at start but from USER_EXPLICIT',
    },
    {
      step_index: 3,
      type: 'PLANNER_RESPONSE',
      created_at: '2026-12-21T15:00:25Z',
      model: 'gemini-4-neon-xhigh',
      input_tokens: 2_000,
      cache_read_tokens: 30_000,
      output_tokens: 300,
    },
  ];
  const report = analyzeTranscriptText(lines.map((l) => JSON.stringify(l)).join('\n'), VALID_UUID);
  assert.equal(report.orchestrator.enabled, false);
  assert.equal(report.orchestrator.active_phase, '');
  assert.equal(report.orchestrator.handoff_count, 0);
  assert.equal(report.user_turn_count, 2);
});

test('GC-O4: Context Runway computes turns to warn/crit, handles stable/shrinking, and compaction pending', () => {
  const buildTurns = (deltas) => {
    const out = [];
    let ctx = 0;
    let idx = 0;
    deltas.forEach((d, ti) => {
      out.push({
        step_index: idx++,
        source: 'USER_EXPLICIT',
        type: 'USER_INPUT',
        created_at: `2026-12-21T15:0${ti}:00Z`,
        content: `<USER_REQUEST>Turn ${ti + 1}</USER_REQUEST>`,
      });
      const prev = ctx;
      ctx = Math.max(1_000, ctx + d);
      out.push({
        step_index: idx++,
        type: 'PLANNER_RESPONSE',
        created_at: `2026-12-21T15:0${ti}:05Z`,
        model: 'gemini-4-neon-xhigh',
        input_tokens: prev === 0 ? ctx : Math.max(0, ctx - prev),
        cache_read_tokens: prev === 0 ? 0 : Math.min(prev, ctx),
        output_tokens: 300,
      });
    });
    return out;
  };

  // Base Step 1 = 50K, then 4 turns of +15K each -> current_context = 110K
  const growLines = buildTurns([50_000, 15_000, 15_000, 15_000, 15_000]);
  const growReport = analyzeTranscriptText(growLines.map((l) => JSON.stringify(l)).join('\n'), VALID_UUID);
  assert.equal(growReport.totals.current_context, 110_000);
  assert.equal(growReport.runway.status, 'projected');
  assert.equal(growReport.runway.avg_growth_per_turn, 15_000);
  assert.equal(growReport.runway.sample_turns, 3);
  assert.equal(growReport.runway.turns_to_warn, 3);
  assert.equal(growReport.runway.turns_to_crit, 13);

  // Flat/shrinking -> stable, null turns
  const flatLines = [
    { step_index: 0, type: 'USER_INPUT', source: 'USER_EXPLICIT', created_at: '2026-12-21T15:00:00Z', content: '<USER_REQUEST>T1</USER_REQUEST>' },
    { step_index: 1, type: 'PLANNER_RESPONSE', created_at: '2026-12-21T15:00:05Z', model: 'gemini-4-neon-xhigh', input_tokens: 80_000, cache_read_tokens: 0, output_tokens: 200 },
    { step_index: 2, type: 'USER_INPUT', source: 'USER_EXPLICIT', created_at: '2026-12-21T15:01:00Z', content: '<USER_REQUEST>T2</USER_REQUEST>' },
    { step_index: 3, type: 'PLANNER_RESPONSE', created_at: '2026-12-21T15:01:05Z', model: 'gemini-4-neon-xhigh', input_tokens: 0, cache_read_tokens: 78_000, output_tokens: 200 },
  ];
  const flatReport = analyzeTranscriptText(flatLines.map((l) => JSON.stringify(l)).join('\n'), VALID_UUID);
  assert.equal(flatReport.runway.status, 'stable');
  assert.equal(flatReport.runway.turns_to_warn, null);
  assert.equal(flatReport.runway.turns_to_crit, null);

  // Pending compaction -> insufficient, null turns
  const pendingLines = [
    ...growLines,
    { step_index: 20, type: 'CHECKPOINT', status: 'DONE', created_at: '2026-12-21T15:10:00Z', output_tokens: 2_500 },
  ];
  const pendingReport = analyzeTranscriptText(pendingLines.map((l) => JSON.stringify(l)).join('\n'), VALID_UUID);
  assert.equal(pendingReport.runway.status, 'insufficient');
  assert.equal(pendingReport.runway.turns_to_warn, null);
  assert.equal(pendingReport.runway.turns_to_crit, null);
});

test('GC-O5 & FM-O5: compaction history records multiple checkpoints, pending EOF, and preserves Orchestrator phase', async () => {
  const lines = [
    { step_index: 0, source: 'USER_EXPLICIT', type: 'USER_INPUT', created_at: '2026-12-21T15:00:00Z', content: '<USER_REQUEST>Long session</USER_REQUEST>' },
    { step_index: 1, type: 'PLANNER_RESPONSE', created_at: '2026-12-21T15:00:05Z', model: 'gemini-4-neon-xhigh', input_tokens: 165_000, cache_read_tokens: 0, output_tokens: 1_000, tool_calls: [{ name: 'exit_plan_mode', args: { plan: 'P' } }] },
    { step_index: 2, type: 'CHECKPOINT', status: 'DONE', created_at: '2026-12-21T15:01:00Z', output_tokens: 3_000 },
    { step_index: 3, type: 'PLANNER_RESPONSE', created_at: '2026-12-21T15:01:10Z', model: 'gemini-4-hydrogen-high', input_tokens: 42_000, cache_read_tokens: 0, output_tokens: 500 },
    { step_index: 4, type: 'PLANNER_RESPONSE', created_at: '2026-12-21T15:02:00Z', model: 'gemini-4-hydrogen-high', input_tokens: 138_000, cache_read_tokens: 42_000, output_tokens: 500 },
    { step_index: 5, type: 'CHECKPOINT', status: 'DONE', created_at: '2026-12-21T15:03:00Z', output_tokens: 2_500 },
    { step_index: 6, type: 'PLANNER_RESPONSE', created_at: '2026-12-21T15:03:10Z', model: 'gemini-4-hydrogen-high', input_tokens: 55_000, cache_read_tokens: 0, output_tokens: 500 },
  ];
  const report = analyzeTranscriptText(lines.map((l) => JSON.stringify(l)).join('\n'), VALID_UUID);
  assert.equal(report.compactions.length, 2);
  assert.deepEqual(
    report.compactions.map((c) => ({
      index: c.index,
      step_index: c.step_index,
      pre_context: c.pre_context,
      post_context: c.post_context,
      saved_tokens: c.saved_tokens,
      saved_pct: c.saved_pct,
      pending: c.pending,
    })),
    [
      { index: 1, step_index: 2, pre_context: 165_000, post_context: 42_000, saved_tokens: 123_000, saved_pct: 74.5, pending: false },
      { index: 2, step_index: 5, pre_context: 180_000, post_context: 55_000, saved_tokens: 125_000, saved_pct: 69.4, pending: false },
    ],
  );
  assert.equal(report.orchestrator.active_phase, 'executor');

  // Pending compaction at EOF
  const eofLines = [
    ...lines,
    { step_index: 7, type: 'CHECKPOINT', status: 'DONE', created_at: '2026-12-21T15:04:00Z', output_tokens: 4_000 },
  ];
  const eofReport = analyzeTranscriptText(eofLines.map((l) => JSON.stringify(l)).join('\n'), VALID_UUID);
  assert.equal(eofReport.compactions.length, 3);
  assert.equal(eofReport.compactions[2].pending, true);
  assert.equal(eofReport.compactions[2].post_context, null);
  assert.equal(eofReport.compactions[2].saved_tokens, null);
  assert.ok(eofReport.compactions[2].estimated_post_context > 0);
  assert.equal(eofReport.orchestrator.active_phase, 'executor');

  // CLI buildHealthSummary exposes orchestrator, runway, compactions
  const { buildHealthSummary } = await import('../skills/session-health/scripts/check_health.mjs');
  const summary = buildHealthSummary(report);
  assert.equal(summary.orchestrator.enabled, true);
  assert.equal(summary.orchestrator.active_phase, 'executor');
  assert.equal(summary.compactions.length, 2);
  assert.ok(summary.runway && typeof summary.runway.status === 'string');

  // SKILL.md mentions Orchestrator & Runway
  const skillMd = readFileSync(new URL('../skills/session-health/SKILL.md', import.meta.url), 'utf8');
  assert.match(skillMd, /Planner vs Executor/i);
  assert.match(skillMd, /runway/i);
});

test('FM-O1 & FM-O2: truncated transcript starting in executor phase and missing model/unmetered executor steps', () => {
  const lines = [
    { step_index: 50, type: 'PLANNER_RESPONSE', created_at: '2026-12-21T15:00:05Z', model: 'gemini-4-hydrogen-high', input_tokens: 40_000, cache_read_tokens: 0, output_tokens: 300 },
    { step_index: 51, type: 'PLANNER_RESPONSE', created_at: '2026-12-21T15:00:10Z' }, // missing model & tokens
    { step_index: 52, source: 'SYSTEM', type: 'USER_INPUT', created_at: '2026-12-21T15:00:15Z', content: '[plan review]\nDone' },
    { step_index: 53, type: 'PLANNER_RESPONSE', created_at: '2026-12-21T15:00:20Z', model: 'gemini-4-neon-xhigh', input_tokens: 42_000, cache_read_tokens: 0, output_tokens: 500 },
  ];
  const report = analyzeTranscriptText(lines.map((l) => JSON.stringify(l)).join('\n'), VALID_UUID);
  assert.equal(report.orchestrator.enabled, true);
  assert.equal(report.orchestrator.active_phase, 'planner');
  assert.equal(report.orchestrator.handoff_count, 1);
  assert.equal(report.orchestrator.executor.steps, 2);
  assert.equal(report.orchestrator.executor.unmetered_steps, 1);
  assert.equal(report.orchestrator.executor.model, 'gemini-4-hydrogen-high');
  assert.equal(report.orchestrator.planner.steps, 1);
  assert.ok(Number.isFinite(report.orchestrator.executor.burn_share_pct));
  assert.ok(Number.isFinite(report.orchestrator.executor.cache_hit_pct));
  assert.ok(Number.isFinite(report.orchestrator.planner.burn_share_pct));
  assert.ok(Number.isFinite(report.orchestrator.planner.cache_hit_pct));
  const step51 = report.steps.find((s) => s.step_index === 51);
  assert.equal(step51.role, 'executor');
  assert.equal(step51.model, 'gemini-4-hydrogen-high');
});

test('FM-O4: UI renders Planner vs Executor live, Runway, Compactions, Compact alert alignment, EN/VI, and XSS safety', async () => {
  const html = readFileSync(new URL('../sidecars/pulse/index.html', import.meta.url), 'utf8');
  const scriptBody = html.match(/<script>([\s\S]*?)<\/script>/i)[1];

  const orchPayload = {
    ok: true,
    session_id: VALID_UUID,
    title: 'Orchestrator UI Test',
    title_source: 'api',
    primary_model: 'gemini-4-neon-xhigh',
    last_model: 'gemini-4-hydrogen-high',
    models: [{ model: 'gemini-4-neon-xhigh' }, { model: 'gemini-4-hydrogen-high' }],
    context_window: 1_000_000,
    ctx_window_pct: 11,
    perf_warn: 150_000,
    perf_crit: 300_000,
    config_perf_warn: 150_000,
    config_perf_crit: 300_000,
    user_turn_count: 3,
    model_step_count: 6,
    tool_call_count: 4,
    error_count: 0,
    cache_miss_count: 1,
    tokens_reloaded_by_miss: 40_000,
    model_switch_count: 0,
    cache_miss_events: [{ step_index: 4, cause: 'idle_timeout', label: 'Nghỉ 10p', reloaded_tokens: 40_000 }],
    compaction_count: 1,
    compactions: [
      { index: 1, step_index: 12, timestamp: 1730000100, pre_context: 180_000, post_context: 55_000, saved_tokens: 125_000, saved_pct: 69.4, pending: false },
    ],
    runway: {
      status: 'projected',
      avg_growth_per_turn: 15_000,
      sample_turns: 3,
      tokens_to_warn: 40_000,
      tokens_to_crit: 190_000,
      turns_to_warn: 3,
      turns_to_crit: 13,
    },
    orchestrator: {
      enabled: true,
      active_phase: 'executor',
      handoff_count: 2,
      planner: {
        role: 'planner',
        model: 'gemini-4-neon-xhigh',
        steps: 3,
        burn_tokens: 36_600,
        burn_share_pct: 52.4,
        cache_hit_pct: 57.7,
        current_context: 33_000,
        peak_context: 33_000,
      },
      executor: {
        role: 'executor',
        model: 'gemini-4-hydrogen-high',
        steps: 3,
        burn_tokens: 33_200,
        burn_share_pct: 47.6,
        cache_hit_pct: 64.0,
        current_context: 32_000,
        peak_context: 32_000,
      },
    },
    totals: {
      base_context: 50_000,
      current_context: 110_000,
      session_growth: 60_000,
      cache_hit_pct: 61.0,
      tokens_saved_by_cache: 102_000,
    },
    optimum: { score: 88, state: 'ok', label: 'Tiếp tục', reason: 'Ổn định' },
    token_trend: { trend_label: 'Ổn định', mean_tokens: 20_000 },
    steps: [
      { step_index: 1, turn_index: 1, role: 'planner', orchestrator_handoff: false, model: 'gemini-4-neon-xhigh', has_usage: true, input_tokens: 50_000, uncached_input_tokens: 50_000, cached_tokens: 0, output_tokens: 1_000, delta_context: 50_000, cache_hit_rate: 0 },
      { step_index: 2, turn_index: 1, role: 'executor', orchestrator_handoff: true, model: 'gemini-4-hydrogen-high', has_usage: true, input_tokens: 52_000, uncached_input_tokens: 52_000, cached_tokens: 0, output_tokens: 500, delta_context: 2_000, cache_hit_rate: 0 },
    ],
    turns: [{ turn_index: 1, step_index: 1, step_count: 2, total_tokens: 100_000, text: 'Build UI' }],
    tools: [],
  };

  const singlePayload = {
    ...orchPayload,
    orchestrator: { enabled: false, active_phase: '', handoff_count: 0, planner: null, executor: null },
    compaction_count: 0,
    compactions: [],
  };

  let activePayload = orchPayload;
  let pollFn = null;
  const elements = new Map();
  const activeTimers = [];

  function makeClassList() {
    const set = new Set();
    return {
      add: (...cls) => cls.forEach((c) => set.add(c)),
      remove: (...cls) => cls.forEach((c) => set.delete(c)),
      toggle: (c, force) => {
        if (force === undefined) { set.has(c) ? set.delete(c) : set.add(c); }
        else if (force) set.add(c);
        else set.delete(c);
      },
      contains: (c) => set.has(c),
    };
  }

  function makeEl(id = '', dataset = {}) {
    const attrs = new Map();
    const listeners = new Map();
    let _innerHTML = '';
    const el = {
      id,
      dataset: { ...dataset },
      style: { props: new Map(), setProperty(k, v) { this.props.set(k, String(v)); }, removeProperty(k) { this.props.delete(k); } },
      hidden: false, disabled: false, open: false, value: '', textContent: '', title: '', scrollTop: 0, children: [], className: '',
      setAttribute(k, v) { attrs.set(k, String(v)); },
      getAttribute(k) { return attrs.get(k) ?? null; },
      addEventListener(type, fn) { if (!listeners.has(type)) listeners.set(type, []); listeners.get(type).push(fn); },
      dispatch(type, targetEl = el) { for (const fn of listeners.get(type) || []) fn({ target: targetEl }); },
      querySelectorAll() { return el.children; },
      querySelector() { return null; },
      closest(sel) {
        if (sel === '[data-lang]' && el.dataset.lang) return el;
        if (sel === '[data-view-mode]' && el.dataset.viewMode) return el;
        return null;
      },
      focus() {}, select() {}, scrollIntoView() {}, contains() { return false; },
    };
    el.classList = makeClassList();
    Object.defineProperty(el, 'innerHTML', {
      get() { return _innerHTML; },
      set(v) {
        _innerHTML = String(v ?? '');
        for (const m of _innerHTML.matchAll(/\bid="([A-Za-z0-9_-]+)"/g)) {
          if (!elements.has(m[1])) elements.set(m[1], makeEl(m[1]));
        }
      },
    });
    if (id) elements.set(id, el);
    return el;
  }

  const ids = [
    'liveDot', 'viewModeBar', 'modelBadge', 'btnRefresh', 'stateBanner', 'appView',
    'compactView', 'compactHeader', 'compactMetaBar', 'compactIdleBadge', 'compactBar',
    'compactCols', 'compactTabsBar', 'compactTabOverviewBtn', 'compactTabSkillsBtn',
    'compactSkillsPanel', 'compactIdleHint', 'compactFooterHint', 'btnCopyHandoffCompact',
    'btnGoDetail', 'detailView', 'statusHeader', 'statusRing', 'statusHeroInfo', 'statusBody',
    'btnCopyHandoff', 'copyFeedback', 'copyFallbackBox', 'accDetails', 'trendBadge',
    'chartSvgHost', 'chartTip', 'detailCompactions', 'tabsBar', 'tabSkillsBtn', 'tabPanel',
    'settingsMeta', 'inpPerfWarn', 'inpPerfCrit', 'btnApplyThresholds', 'btnResetThresholds',
    'settingsMsg', 'themeModeBar', 'accentPresetBar', 'inpAccentColor', 'inpColorCache',
    'inpColorNew', 'inpColorOut', 'btnResetAppearance', 'langBar', 'accHistory', 'accSettings',
  ];
  for (const id of ids) makeEl(id);

  const btnLangEn = makeEl('', { lang: 'en' });
  const btnLangVi = makeEl('', { lang: 'vi' });
  elements.get('langBar').children = [btnLangEn, btnLangVi];

  const sandbox = {
    window: {
      sidecar: {
        conversationId: VALID_UUID,
        async fetch(url) {
          if (String(url).includes('/api/preferences')) return { ok: true, async json() { return { ok: true, preferences: {} }; } };
          return { ok: true, async json() { return activePayload; } };
        },
      },
      matchMedia: () => ({ matches: false, addEventListener() {} }),
    },
    document: {
      hidden: false, activeElement: null, documentElement: makeEl('html'), body: makeEl('body'), head: makeEl('head'),
      getElementById: (id) => elements.get(id) || null,
      createElement: () => makeEl(),
    },
    location: { search: '' },
    localStorage: { getItem: () => null, setItem() {}, removeItem() {} },
    navigator: { clipboard: { async writeText() {} } },
    getComputedStyle: () => ({ getPropertyValue: () => '', backgroundColor: '' }),
    setInterval: (fn) => { pollFn = fn; return 1; },
    setTimeout: (fn, ms) => { const id = setTimeout(fn, Math.min(Number(ms) || 0, 5)); activeTimers.push(id); return id; },
    clearTimeout: (id) => clearTimeout(id),
    URLSearchParams, Date, Math, Number, String, Boolean, Array, Set, Map, Object, JSON,
  };
  sandbox.globalThis = sandbox;

  try {
    vm.runInNewContext(scriptBody, sandbox);
    await new Promise((r) => setTimeout(r, 25));

    const colsHtml = elements.get('compactCols').innerHTML;
    // Track A #1: .bd-table has ONLY 3 context rows; alerts live outside .bd-table in .compact-alerts
    const bdTableMatch = colsHtml.match(/<table class="bd-table">[\s\S]*?<\/table>/);
    assert.ok(bdTableMatch, 'Compact view must render .bd-table');
    assert.equal((bdTableMatch[0].match(/<tr\b/g) || []).length, 4, 'thead tr + 3 context rows only inside .bd-table');
    assert.doesNotMatch(bdTableMatch[0], /Gãy cache|Đổi model/);
    assert.match(colsHtml, /compact-alerts[\s\S]*?Gãy cache[\s\S]*?1 lần[\s\S]*?40\.0K/);

    // Planner vs Executor table visible in both Compact and Detail
    assert.match(colsHtml, /Planner vs Executor/);
    assert.match(colsHtml, /Handoffs:\s*2×/);
    assert.match(colsHtml, /orch-row-active[\s\S]*?Executor/);
    assert.match(elements.get('statusBody').innerHTML, /Planner vs Executor/);

    // Runway and compaction history visible
    assert.match(colsHtml, /~3 lượt/);
    assert.match(colsHtml, /180\.0K → 55\.0K/);
    assert.equal(elements.get('detailCompactions').hidden, false);
    assert.match(elements.get('detailCompactions').innerHTML, /180\.0K → 55\.0K[\s\S]*?69\.4%/);

    // Steps tab shows role badges and neutral Handoff (no false model switch)
    const tabHtml = elements.get('tabPanel').innerHTML;
    assert.match(tabHtml, /tag-role-planner/);
    assert.match(tabHtml, /tag-role-executor/);
    assert.match(tabHtml, /tag-handoff/);
    assert.doesNotMatch(tabHtml, /Đổi model/);

    // Live poll flips active_phase executor -> planner
    activePayload = {
      ...orchPayload,
      orchestrator: { ...orchPayload.orchestrator, active_phase: 'planner' },
    };
    pollFn();
    await new Promise((r) => setTimeout(r, 25));
    assert.match(elements.get('compactCols').innerHTML, /orch-row-active[\s\S]*?Planner/);

    // Custom thresholds dynamically update Runway
    elements.get('inpPerfWarn').value = '125000';
    elements.get('inpPerfCrit').value = '200000';
    elements.get('btnApplyThresholds').dispatch('click');
    assert.match(elements.get('compactCols').innerHTML, /~1 lượt/);

    // EN switch
    elements.get('langBar').dispatch('click', btnLangEn);
    assert.match(elements.get('compactCols').innerHTML, /~1 turn/);

    // XSS in model names escaped
    activePayload = {
      ...orchPayload,
      orchestrator: {
        ...orchPayload.orchestrator,
        planner: { ...orchPayload.orchestrator.planner, model: '<img src=x onerror=alert(1)>' },
        executor: { ...orchPayload.orchestrator.executor, model: '<script>evil()</script>' },
      },
    };
    pollFn();
    await new Promise((r) => setTimeout(r, 25));
    assert.doesNotMatch(elements.get('compactCols').innerHTML, /<img\b|<script\b/i);
    assert.doesNotMatch(elements.get('statusBody').innerHTML, /<img\b|<script\b/i);

    // Single-model hides Planner vs Executor
    activePayload = singlePayload;
    pollFn();
    await new Promise((r) => setTimeout(r, 25));
    assert.doesNotMatch(elements.get('compactCols').innerHTML, /Planner vs Executor/);
    assert.doesNotMatch(elements.get('statusBody').innerHTML, /Planner vs Executor/);
    assert.equal(elements.get('detailCompactions').hidden, true);
  } finally {
    activeTimers.forEach((id) => clearTimeout(id));
  }
});

test('Slice 1 audit regressions: post-compact runway ignores reset delta, PLANNER_RESPONSE [plan review] ignored, unmetered executor avoids planner model leak, superseded compaction renders cleanly', () => {
  // 1. Critical #1: post-compaction reset delta must NOT pull runway negative
  const postCompactLines = [
    { step_index: 0, source: 'USER_EXPLICIT', type: 'USER_INPUT', created_at: '2026-12-21T15:00:00Z', content: '<USER_REQUEST>T1</USER_REQUEST>' },
    { step_index: 1, type: 'PLANNER_RESPONSE', created_at: '2026-12-21T15:00:05Z', model: 'gemini-4-neon-xhigh', input_tokens: 165_000, cache_read_tokens: 0, output_tokens: 500 },
    { step_index: 2, type: 'CHECKPOINT', status: 'DONE', created_at: '2026-12-21T15:01:00Z', output_tokens: 2_000 },
    { step_index: 3, source: 'USER_EXPLICIT', type: 'USER_INPUT', created_at: '2026-12-21T15:01:05Z', content: '<USER_REQUEST>T2</USER_REQUEST>' },
    { step_index: 4, type: 'PLANNER_RESPONSE', created_at: '2026-12-21T15:01:10Z', model: 'gemini-4-neon-xhigh', input_tokens: 42_000, cache_read_tokens: 0, output_tokens: 300 },
    { step_index: 5, source: 'USER_EXPLICIT', type: 'USER_INPUT', created_at: '2026-12-21T15:02:00Z', content: '<USER_REQUEST>T3</USER_REQUEST>' },
    { step_index: 6, type: 'PLANNER_RESPONSE', created_at: '2026-12-21T15:02:05Z', model: 'gemini-4-neon-xhigh', input_tokens: 20_000, cache_read_tokens: 42_000, output_tokens: 300 },
    { step_index: 7, source: 'USER_EXPLICIT', type: 'USER_INPUT', created_at: '2026-12-21T15:03:00Z', content: '<USER_REQUEST>T4</USER_REQUEST>' },
    { step_index: 8, type: 'PLANNER_RESPONSE', created_at: '2026-12-21T15:03:05Z', model: 'gemini-4-neon-xhigh', input_tokens: 20_000, cache_read_tokens: 62_000, output_tokens: 300 },
  ];
  const pcReport = analyzeTranscriptText(postCompactLines.map((l) => JSON.stringify(l)).join('\n'), VALID_UUID);
  assert.equal(pcReport.runway.status, 'projected');
  assert.equal(pcReport.runway.avg_growth_per_turn, 20_000);
  assert.equal(pcReport.runway.sample_turns, 2);
  assert.equal(pcReport.runway.turns_to_warn, 4); // (150K - 82K) / 20K = 3.4 -> 4

  // 2. Critical #2: PLANNER_RESPONSE starting with [plan review] must NOT be swallowed or trigger orchestrator
  const modelProseLines = [
    { step_index: 0, source: 'USER_EXPLICIT', type: 'USER_INPUT', created_at: '2026-12-21T15:00:00Z', content: '<USER_REQUEST>Summarize</USER_REQUEST>' },
    { step_index: 1, source: 'MODEL', type: 'PLANNER_RESPONSE', created_at: '2026-12-21T15:00:05Z', model: 'gemini-4-neon-xhigh', input_tokens: 50_000, cache_read_tokens: 0, output_tokens: 400, content: '[plan review] Summary of your plan...' },
  ];
  const mpReport = analyzeTranscriptText(modelProseLines.map((l) => JSON.stringify(l)).join('\n'), VALID_UUID);
  assert.equal(mpReport.orchestrator.enabled, false);
  assert.equal(mpReport.token_step_count, 1);
  assert.equal(mpReport.totals.current_context, 50_000);

  // 3. Important #4: First Executor step missing model/tokens must NOT inherit Planner model
  const execLeakLines = [
    { step_index: 0, source: 'USER_EXPLICIT', type: 'USER_INPUT', created_at: '2026-12-21T15:00:00Z', content: '<USER_REQUEST>Go</USER_REQUEST>' },
    { step_index: 1, source: 'MODEL', type: 'PLANNER_RESPONSE', created_at: '2026-12-21T15:00:05Z', model: 'gemini-4-neon-xhigh', input_tokens: 40_000, cache_read_tokens: 0, output_tokens: 400, tool_calls: [{ name: 'exit_plan_mode', args: { plan: 'X' } }] },
    { step_index: 2, source: 'MODEL', type: 'PLANNER_RESPONSE', created_at: '2026-12-21T15:00:10Z' }, // unmetered & missing model
    { step_index: 3, source: 'MODEL', type: 'PLANNER_RESPONSE', created_at: '2026-12-21T15:00:15Z', model: 'gemini-4-hydrogen-high', input_tokens: 42_000, cache_read_tokens: 0, output_tokens: 300 },
  ];
  const elReport = analyzeTranscriptText(execLeakLines.map((l) => JSON.stringify(l)).join('\n'), VALID_UUID);
  assert.deepEqual(elReport.orchestrator.executor.models, ['gemini-4-hydrogen-high']);
  assert.equal(elReport.steps.find((s) => s.step_index === 2).model, 'unknown');

  // 4. Minor #6: Truncated executor-only session does NOT leak executor model onto planner
  const execOnlyLines = [
    { step_index: 10, source: 'MODEL', type: 'PLANNER_RESPONSE', created_at: '2026-12-21T15:00:05Z', model: 'gemini-4-hydrogen-high', input_tokens: 40_000, cache_read_tokens: 0, output_tokens: 300 },
    { step_index: 11, source: 'SYSTEM', type: 'SYSTEM_MESSAGE', created_at: '2026-12-21T15:00:10Z', content: '[plan review]\nDone' },
  ];
  const eoReport = analyzeTranscriptText(execOnlyLines.map((l) => JSON.stringify(l)).join('\n'), VALID_UUID);
  assert.equal(eoReport.orchestrator.enabled, true);
  assert.equal(eoReport.orchestrator.planner.model, 'unknown');
  assert.equal(eoReport.orchestrator.executor.model, 'gemini-4-hydrogen-high');

  // 5. Important #3: formatCompactionSummary handles superseded checkpoint (post_context: null, pending: false)
  const html = readFileSync(new URL('../sidecars/pulse/index.html', import.meta.url), 'utf8');
  const extractFn = (name) => {
    const startIdx = html.indexOf(`function ${name}(`);
    const braceStart = html.indexOf('{', startIdx);
    let depth = 0;
    for (let i = braceStart; i < html.length; i++) {
      if (html[i] === '{') depth += 1;
      else if (html[i] === '}') { depth -= 1; if (depth === 0) return html.slice(startIdx, i + 1); }
    }
    throw new Error(`Unbalanced braces for ${name}`);
  };
  const formatCompactionSummary = new Function(
    'c',
    'isEn',
    `${extractFn('fmtTok')}\n${extractFn('formatCompactionSummary')}\nreturn formatCompactionSummary(c, isEn);`,
  );
  assert.equal(
    formatCompactionSummary({ pre_context: 165_000, post_context: null, saved_pct: null, pending: false }, false),
    '165.0K → — (đã ghi đè)',
  );
  assert.equal(
    formatCompactionSummary({ pre_context: 165_000, post_context: null, saved_pct: null, pending: false }, true),
    '165.0K → — (superseded)',
  );
});

test('GC-L1 & GC-L2 & FM-L1/L2: normalizeRunState, fetchConversationMeta, and fetchChildConversations enforce loopback & empty proto handling', async () => {
  assert.equal(normalizeRunState('RUN_STATE_RUNNING'), 'running');
  assert.equal(normalizeRunState('RUN_STATE_IDLE'), 'idle');
  assert.equal(normalizeRunState('RUN_STATE_CANCELLING'), 'cancelling');
  assert.equal(normalizeRunState('RUN_STATE_UNSPECIFIED'), 'unknown');
  assert.equal(normalizeRunState('UNKNOWN_ENUM'), 'unknown');
  assert.equal(normalizeRunState(null), 'unknown');
  assert.equal(normalizeRunState(undefined), 'unknown');

  const env = { ANTIGRAVITY_LS_ADDRESS: '127.0.0.1:41234', ANTIGRAVITY_CSRF_TOKEN: 'csrf-tok' };
  const childId = '22222222-3333-4444-8555-666666666666';
  const parentId = '33333333-4444-4555-8666-777777777777';

  // fetchConversationMeta returns full metadata + guards raw voice XML
  const seenCalls = [];
  const meta = await fetchConversationMeta(VALID_UUID, {
    env,
    fetchImpl: async (url, opts) => {
      seenCalls.push({ url, opts });
      return {
        ok: true,
        async json() {
          return {
            id: VALID_UUID,
            metadata: {
              createTime: '2026-12-22T13:11:07Z',
              parentConversationId: parentId,
              rootConversationId: parentId,
            },
            annotations: { title: '<voice_instructions>secret</voice_instructions>' },
            state: {
              summary: 'Fallback summary title',
              runState: 'RUN_STATE_RUNNING',
              updateTime: '2026-12-22T13:29:33Z',
            },
          };
        },
      };
    },
  });
  assert.equal(seenCalls.length, 1);
  assert.equal(seenCalls[0].url, 'http://127.0.0.1:41234/product.v1.ConversationService/GetConversation');
  assert.equal(seenCalls[0].opts.redirect, 'error');
  assert.equal(seenCalls[0].opts.headers['x-antigravity-csrf-token'], 'csrf-tok');
  assert.deepEqual(meta, {
    id: VALID_UUID,
    title: 'Fallback summary title',
    run_state: 'running',
    raw_run_state: 'RUN_STATE_RUNNING',
    create_time: '2026-12-22T13:11:07Z',
    update_time: '2026-12-22T13:29:33Z',
    parent_conversation_id: parentId,
    root_conversation_id: parentId,
  });

  // Backwards-compatible fetchConversationTitle wrapper
  const wrappedTitle = await fetchConversationTitle(VALID_UUID, {
    env,
    fetchImpl: async () => ({
      ok: true,
      async json() {
        return { annotations: { title: 'Wrapper Title' }, state: { runState: 'RUN_STATE_IDLE' } };
      },
    }),
  });
  assert.equal(wrappedTitle, 'Wrapper Title');

  // Non-loopback host, missing env, invalid UUID, HTTP 500, timeout -> null
  let called = 0;
  const guardFetch = async () => { called += 1; return { ok: true, async json() { return {}; } }; };
  assert.equal(await fetchConversationMeta(VALID_UUID, { env: { ANTIGRAVITY_LS_ADDRESS: 'evil.example:443', ANTIGRAVITY_CSRF_TOKEN: 'x' }, fetchImpl: guardFetch }), null);
  assert.equal(await fetchConversationMeta(VALID_UUID, { env: {}, fetchImpl: guardFetch }), null);
  assert.equal(await fetchConversationMeta('../../etc/passwd', { env, fetchImpl: guardFetch }), null);
  assert.equal(called, 0);

  assert.equal(await fetchConversationMeta(VALID_UUID, { env, fetchImpl: async () => ({ ok: false, status: 500 }) }), null);
  const timedOutMeta = await fetchConversationMeta(VALID_UUID, {
    env,
    timeoutMs: 50,
    fetchImpl: (_url, opts) => new Promise((_resolve, reject) => {
      opts.signal.addEventListener('abort', () => reject(new Error('aborted')));
    }),
  });
  assert.equal(timedOutMeta, null);

  // fetchChildConversations: empty proto `{}` -> [] (NOT error)
  const emptyKids = await fetchChildConversations(VALID_UUID, {
    env,
    fetchImpl: async (url, opts) => {
      assert.equal(url, 'http://127.0.0.1:41234/product.v1.ConversationService/ListConversations');
      assert.equal(opts.redirect, 'error');
      const body = JSON.parse(opts.body);
      assert.equal(body.parentConversationId, VALID_UUID);
      assert.equal(body.includeArchived, true);
      return { ok: true, async json() { return {}; } };
    },
  });
  assert.deepEqual(emptyKids, []);

  // Filters malformed child IDs and normalizes valid children
  const mixedKids = await fetchChildConversations(VALID_UUID, {
    env,
    fetchImpl: async () => ({
      ok: true,
      async json() {
        return {
          conversations: [
            { id: '../../bad-id', state: { runState: 'RUN_STATE_RUNNING' } },
            {
              id: childId,
              metadata: {
                createTime: '2026-12-22T13:11:22Z',
                parentConversationId: VALID_UUID,
                rootConversationId: VALID_UUID,
              },
              annotations: {},
              state: { runState: 'RUN_STATE_CANCELLING', updateTime: '2026-12-22T13:19:16Z' },
            },
          ],
        };
      },
    }),
  });
  assert.equal(mixedKids.length, 1);
  assert.equal(mixedKids[0].id, childId);
  assert.equal(mixedKids[0].run_state, 'cancelling');
  assert.equal(mixedKids[0].title, '');

  // Invalid host or HTTP error -> null (distinguishes offline from empty list)
  assert.equal(await fetchChildConversations(VALID_UUID, { env: { ANTIGRAVITY_LS_ADDRESS: '8.8.8.8:80', ANTIGRAVITY_CSRF_TOKEN: 'x' }, fetchImpl: guardFetch }), null);
  assert.equal(await fetchChildConversations(VALID_UUID, { env, fetchImpl: async () => ({ ok: false, status: 503 }) }), null);
  assert.equal(called, 0);
});

test('GC-S1 & FM-L5: analyzeTranscriptText correlates invoke_subagent and swarm add calls safely without guessing ambiguous parallel IDs', () => {
  const idA = 'aaaaaaaa-1111-4111-8111-111111111111';
  const idB = 'bbbbbbbb-2222-4222-8222-222222222222';
  const idC = 'cccccccc-3333-4333-8333-333333333333';
  const idD = 'dddddddd-4444-4444-8444-444444444444';

  const lines = [
    { step_index: 0, source: 'USER_EXPLICIT', type: 'USER_INPUT', created_at: '2026-12-22T13:00:00Z', content: '<USER_REQUEST>Audit</USER_REQUEST>' },
    // Single invoke_subagent followed by GENERIC tool result containing conversationId
    {
      step_index: 1,
      source: 'MODEL',
      type: 'PLANNER_RESPONSE',
      created_at: '2026-12-22T13:00:05Z',
      model: 'gemini-4-neon-xhigh',
      input_tokens: 20_000,
      cache_read_tokens: 0,
      output_tokens: 300,
      tool_calls: [{ name: 'invoke_subagent', args: { TypeName: 'research', Role: 'Independent Auditor', Model: 'pro', Workspace: 'inherit' } }],
    },
    {
      step_index: 2,
      source: 'MODEL',
      type: 'GENERIC',
      created_at: '2026-12-22T13:00:06Z',
      content: JSON.stringify({ conversationId: idA, status: 'started' }),
    },
    // Parallel 2 invoke_subagent calls with 2 matching GENERIC results
    {
      step_index: 3,
      source: 'MODEL',
      type: 'PLANNER_RESPONSE',
      created_at: '2026-12-22T13:00:10Z',
      model: 'gemini-4-neon-xhigh',
      input_tokens: 2_000,
      cache_read_tokens: 20_000,
      output_tokens: 300,
      tool_calls: [
        { name: 'invoke_subagent', args: { TypeName: 'research', Role: 'Alpha Reader', Model: 'flash' } },
        { name: 'invoke_subagent', args: { TypeName: 'browser', Role: 'Beta Checker', Model: 'flash' } },
      ],
    },
    {
      step_index: 4,
      source: 'MODEL',
      type: 'GENERIC',
      created_at: '2026-12-22T13:00:11Z',
      content: `Created subagent conversationId: ${idB}`,
    },
    {
      step_index: 5,
      source: 'MODEL',
      type: 'GENERIC',
      created_at: '2026-12-22T13:00:11Z',
      content: `Created subagent conversation_id="${idC}"`,
    },
    // Ambiguous parallel calls (2 calls, only 1 UUID returned) -> MUST NOT guess
    {
      step_index: 6,
      source: 'MODEL',
      type: 'PLANNER_RESPONSE',
      created_at: '2026-12-22T13:00:20Z',
      model: 'gemini-4-neon-xhigh',
      input_tokens: 2_000,
      cache_read_tokens: 22_000,
      output_tokens: 300,
      tool_calls: [
        { name: 'invoke_subagent', args: { TypeName: 'research', Role: 'Ambiguous One' } },
        { name: 'invoke_subagent', args: { TypeName: 'research', Role: 'Ambiguous Two' } },
      ],
    },
    {
      step_index: 7,
      source: 'MODEL',
      type: 'GENERIC',
      created_at: '2026-12-22T13:00:21Z',
      content: `Only one returned conversationId: ${idD}`,
    },
    // Swarm add call
    {
      step_index: 8,
      source: 'MODEL',
      type: 'PLANNER_RESPONSE',
      created_at: '2026-12-22T13:00:30Z',
      model: 'gemini-4-neon-xhigh',
      input_tokens: 1_000,
      cache_read_tokens: 24_000,
      output_tokens: 200,
      tool_calls: [
        { name: 'swarm', args: { action: 'add', name: 'worker-ui', model: 'gemini-4-hydrogen-high', workspace: 'share' } },
        { name: 'swarm', args: { action: 'status' } },
      ],
    },
  ];

  const report = analyzeTranscriptText(makeJsonl(lines), VALID_UUID, TEST_CONFIG);
  assert.ok(Array.isArray(report.subagent_invocations));
  assert.equal(report.subagent_invocations.length, 6);

  const byRole = new Map(report.subagent_invocations.map((x) => [x.role, x]));
  assert.equal(byRole.get('Independent Auditor').conversation_id, idA);
  assert.equal(byRole.get('Independent Auditor').type_name, 'research');
  assert.equal(byRole.get('Independent Auditor').requested_model, 'pro');

  assert.equal(byRole.get('Alpha Reader').conversation_id, idB);
  assert.equal(byRole.get('Beta Checker').conversation_id, idC);

  assert.equal(byRole.get('Ambiguous One').conversation_id, '');
  assert.equal(byRole.get('Ambiguous Two').conversation_id, '');

  assert.equal(byRole.get('worker-ui').type_name, 'swarm');
  assert.equal(byRole.get('worker-ui').requested_model, 'gemini-4-hydrogen-high');
});

test('GC-S1, GC-S3, FM-L3: collectSubagentTree handles Depth-2 /boost tree, waiting_subagent, missing transcripts, cycles, caps, and offline fallback', async () => {
  const rootId = '11111111-1111-4111-8111-111111111111';
  const d1Id = '22222222-2222-4222-8222-222222222222';
  const d2RunId = '33333333-3333-4333-8333-333333333333';
  const d2MissId = '44444444-4444-4444-8444-444444444444';

  const childrenMap = {
    [rootId]: [
      { id: rootId, run_state: 'idle', title: '', create_time: '2026-12-22T13:11:00Z', update_time: '2026-12-22T13:19:00Z' }, // cycle self -> ignored
      { id: d1Id, run_state: 'idle', title: '', create_time: '2026-12-22T13:11:22Z', update_time: '2026-12-22T13:29:47Z' },
    ],
    [d1Id]: [
      { id: rootId, run_state: 'idle', title: '', create_time: '2026-12-22T13:11:00Z', update_time: '2026-12-22T13:29:00Z' }, // cycle parent -> ignored
      { id: d2RunId, run_state: 'running', title: '', create_time: '2026-12-22T13:29:43Z', update_time: '2026-12-22T13:36:21Z' },
      { id: d2MissId, run_state: 'idle', title: '', create_time: '2026-12-22T13:11:30Z', update_time: '2026-12-22T13:18:30Z' },
    ],
  };

  const reportsMap = {
    [d1Id]: {
      ok: true,
      session_id: d1Id,
      title: `Session ${d1Id.slice(0, 8)}`,
      last_model: 'gemini-4-neon-high',
      model_step_count: 5,
      tool_call_count: 3,
      error_count: 0,
      totals: { uncached_input_tokens: 20_000, output_tokens: 5_000, total_tokens: 65_000, peak_context: 40_000, cache_hit_pct: 61.5 },
      subagent_invocations: [
        { conversation_id: d2RunId, role: 'Repo Scanner', type_name: 'research', requested_model: 'carbon' },
      ],
    },
    [d2RunId]: {
      ok: true,
      session_id: d2RunId,
      title: 'Deep scan repos',
      last_model: 'gemini-4-carbon-high',
      model_step_count: 3,
      tool_call_count: 7,
      error_count: 1,
      totals: { uncached_input_tokens: 12_000, output_tokens: 3_000, total_tokens: 35_000, peak_context: 25_000, cache_hit_pct: 57.1 },
      subagent_invocations: [],
    },
    [d2MissId]: null, // missing transcript / ENOENT
  };

  const tree = await collectSubagentTree(rootId, {
    fetchChildren: async (pid) => childrenMap[pid] || [],
    readChildReport: async (cid) => {
      if (cid === d2MissId) return null;
      return reportsMap[cid] || null;
    },
    parentInvocations: [
      { conversation_id: d1Id, role: 'DeepInvestigator', type_name: 'self', requested_model: 'inherit' },
    ],
  });

  assert.equal(tree.available, true);
  assert.equal(tree.source, 'rpc');
  assert.equal(tree.total, 3);
  assert.equal(tree.running_count, 1);
  assert.equal(tree.cancelling_count, 0);
  assert.equal(tree.idle_count, 2);
  assert.equal(tree.truncated, false);
  assert.equal(tree.total_burn_tokens, 40_000);
  assert.equal(tree.total_tokens, 100_000);
  assert.equal(tree.total_steps, 8);
  assert.equal(tree.total_tool_calls, 10);
  assert.deepEqual(tree.distinct_models.sort(), ['gemini-4-carbon-high', 'gemini-4-neon-high']);

  const itemById = new Map(tree.items.map((x) => [x.id, x]));
  assert.equal(itemById.get(d1Id).depth, 1);
  assert.equal(itemById.get(d1Id).label, 'DeepInvestigator');
  assert.equal(itemById.get(d1Id).type_name, 'self');
  assert.equal(itemById.get(d1Id).burn_tokens, 25_000);

  assert.equal(itemById.get(d2RunId).depth, 2);
  assert.equal(itemById.get(d2RunId).parent_id, d1Id);
  assert.equal(itemById.get(d2RunId).label, 'Repo Scanner');
  assert.equal(itemById.get(d2RunId).run_state, 'running');
  assert.equal(itemById.get(d2RunId).model, 'gemini-4-carbon-high');
  assert.equal(itemById.get(d2RunId).burn_tokens, 15_000);

  assert.equal(itemById.get(d2MissId).depth, 2);
  assert.equal(itemById.get(d2MissId).label, `Subagent #${d2MissId.slice(0, 8)}`);
  assert.equal(itemById.get(d2MissId).model, '');
  assert.equal(itemById.get(d2MissId).steps, 0);
  assert.equal(itemById.get(d2MissId).burn_tokens, 0);

  // Effective run state promotes parent IDLE -> waiting_subagent when depth-2 is running
  assert.equal(computeEffectiveRunState('idle', tree), 'waiting_subagent');
  assert.equal(computeEffectiveRunState('running', tree), 'running');
  assert.equal(computeEffectiveRunState('cancelling', tree), 'cancelling');
  assert.equal(computeEffectiveRunState('idle', { running_count: 0, cancelling_count: 0 }), 'idle');
  assert.equal(computeEffectiveRunState('unknown', { running_count: 0, cancelling_count: 0 }), 'unknown');
  assert.equal(computeEffectiveRunState('unknown', { running_count: 1, cancelling_count: 0 }), 'waiting_subagent');

  // Empty RPC `{}` -> []
  const emptyTree = await collectSubagentTree(rootId, {
    fetchChildren: async () => [],
    readChildReport: async () => null,
    parentInvocations: [],
  });
  assert.equal(emptyTree.total, 0);
  assert.deepEqual(emptyTree.items, []);

  // Offline fallback (fetchChildren returns null) + readChildReport throws EPERM -> isolated
  const offlineTree = await collectSubagentTree(rootId, {
    fetchChildren: async () => null,
    readChildReport: async () => { const e = new Error('EPERM'); e.code = 'EPERM'; throw e; },
    parentInvocations: [
      { conversation_id: d1Id, role: 'Offline Worker', type_name: 'research', requested_model: 'flash' },
      { conversation_id: '', role: 'Unbound Worker', type_name: 'research', requested_model: 'flash' },
    ],
  });
  assert.equal(offlineTree.available, false);
  assert.equal(offlineTree.source, 'transcript');
  assert.equal(offlineTree.total, 1);
  assert.equal(offlineTree.items[0].id, d1Id);
  assert.equal(offlineTree.items[0].run_state, 'unknown');
  assert.equal(offlineTree.items[0].label, 'Offline Worker');

  // Cap enforcement (> maxTotal = 25) preserves running nodes & reports exact total + truncated
  const manyKids = Array.from({ length: 30 }, (_, i) => ({
    id: `55555555-5555-4555-8555-${String(i).padStart(12, '0')}`,
    run_state: i === 29 ? 'running' : 'idle',
    title: '',
    create_time: '2026-12-22T13:00:00Z',
    update_time: `2026-12-22T13:${String(i).padStart(2, '0')}:00Z`,
  }));
  const capped = await collectSubagentTree(rootId, {
    fetchChildren: async (pid) => (pid === rootId ? manyKids : []),
    readChildReport: async () => null,
    maxTotal: 25,
  });
  assert.equal(capped.total, 30);
  assert.equal(capped.items.length, 25);
  assert.equal(capped.truncated, true);
  assert.equal(capped.running_count, 1);
  assert.ok(capped.items.some((x) => x.run_state === 'running'), 'Active running node must be preserved under cap');
});

test('GC-S4: check_health.mjs buildHealthSummary parity, backwards-compat string title, SKILL.md, and main.mjs Slice 2 contracts', async () => {
  const { buildHealthSummary } = await import('../skills/session-health/scripts/check_health.mjs');
  const baseReport = analyzeTranscriptText(
    makeJsonl([
      { step_index: 0, type: 'USER_INPUT', created_at: '2026-12-22T13:00:00Z', content: 'Test' },
      { step_index: 1, type: 'PLANNER_RESPONSE', model: 'gemini-4-neon-xhigh', created_at: '2026-12-22T13:00:02Z', input_tokens: 20_000, cache_read_tokens: 0, output_tokens: 1_000 },
    ]),
    VALID_UUID,
    TEST_CONFIG,
  );

  // Backwards-compatible string title
  const legacy = buildHealthSummary(baseReport, 'Legacy Title');
  assert.equal(legacy.title, 'Legacy Title');
  assert.equal(legacy.title_source, 'api');
  assert.equal(legacy.live_state.available, false);
  assert.equal(legacy.live_state.effective_run_state, 'unknown');
  assert.equal(legacy.subagents.total, 0);

  // Full live meta + subagents
  const full = buildHealthSummary(
    baseReport,
    { title: 'Live Title', run_state: 'idle', update_time: '2026-12-22T13:05:00Z', parent_conversation_id: '' },
    { available: true, source: 'rpc', total: 1, running_count: 1, cancelling_count: 0, idle_count: 0, total_burn_tokens: 15_000, items: [{ id: '22222222-3333-4444-8555-666666666666', depth: 1, label: 'Auditor', run_state: 'running', model: 'gemini-4-carbon-high', burn_tokens: 15_000 }] },
  );
  assert.equal(full.live_state.available, true);
  assert.equal(full.live_state.run_state, 'idle');
  assert.equal(full.live_state.effective_run_state, 'waiting_subagent');
  assert.equal(full.live_state.active_subagents, 1);
  assert.equal(full.subagents.tree_burn_tokens, 21_000 + 15_000);

  const skillMd = readFileSync(new URL('../skills/session-health/SKILL.md', import.meta.url), 'utf8');
  assert.match(skillMd, /live_state/i);
  assert.match(skillMd, /subagents/i);

  const mainJs = readFileSync(new URL('../sidecars/pulse/main.mjs', import.meta.url), 'utf8');
  assert.match(mainJs, /MAX_CACHE_SIZE\s*=\s*30/);
  assert.match(mainJs, /MAX_SUBAGENT_CACHE_SIZE\s*=\s*40/);
  assert.match(mainJs, /LIVE_META_TTL_MS\s*=\s*2_?000/);
  assert.match(mainJs, /fetchConversationMeta/);
  assert.match(mainJs, /fetchChildConversations/);
  assert.match(mainJs, /collectSubagentTree/);
  assert.match(mainJs, /computeEffectiveRunState/);
  assert.match(mainJs, /live_state/);
  assert.match(mainJs, /subagents/);
});

test('FM-L4 & GC-L1..S4: index.html live runState badge, Idle suppression, Depth-2 Subagents UI, EN/VI, tab reset, and XSS escaping', async () => {
  const html = readFileSync(new URL('../sidecars/pulse/index.html', import.meta.url), 'utf8');
  const scriptBody = html.match(/<script>([\s\S]*?)<\/script>/i)[1];

  const oldTsSec = Math.floor(Date.now() / 1000) - 600; // 10m ago
  const subPayload = {
    ok: true,
    session_id: VALID_UUID,
    title: 'Boost Workflow',
    title_source: 'api',
    primary_model: 'gemini-4-neon-xhigh',
    last_model: 'gemini-4-neon-xhigh',
    models: [{ model: 'gemini-4-neon-xhigh' }],
    context_window: 1_000_000,
    ctx_window_pct: 8.1,
    perf_warn: 150_000,
    perf_crit: 300_000,
    config_perf_warn: 150_000,
    config_perf_crit: 300_000,
    last_step_timestamp: oldTsSec,
    user_turn_count: 1,
    model_step_count: 8,
    tool_call_count: 17,
    error_count: 0,
    cache_miss_count: 0,
    tokens_reloaded_by_miss: 0,
    model_switch_count: 0,
    cache_miss_events: [],
    compaction_count: 0,
    compactions: [],
    orchestrator: { enabled: false, active_phase: '', handoff_count: 0, planner: null, executor: null },
    runway: null,
    live_state: {
      available: true,
      run_state: 'idle',
      effective_run_state: 'waiting_subagent',
      active_subagents: 1,
      update_time: '2026-12-22T13:36:21Z',
      parent_conversation_id: '',
    },
    subagents: {
      available: true,
      source: 'rpc',
      total: 2,
      running_count: 1,
      cancelling_count: 0,
      idle_count: 1,
      truncated: false,
      total_burn_tokens: 40_000,
      tree_burn_tokens: 100_000,
      total_tokens: 90_000,
      total_steps: 7,
      total_tool_calls: 9,
      distinct_models: ['gemini-4-neon-high', 'gemini-4-carbon-high'],
      items: [
        {
          id: '22222222-2222-4222-8222-222222222222',
          parent_id: VALID_UUID,
          depth: 1,
          label: 'DeepInvestigator',
          type_name: 'self',
          run_state: 'idle',
          model: 'gemini-4-neon-high',
          steps: 4,
          tool_calls: 3,
          burn_tokens: 25_000,
          peak_context: 40_000,
          cache_hit_pct: 61.5,
          started_at_ms: Date.now() - 120_000,
          updated_at_ms: Date.now() - 30_000,
        },
        {
          id: '33333333-3333-4333-8333-333333333333',
          parent_id: '22222222-2222-4222-8222-222222222222',
          depth: 2,
          label: 'Repo <img src=x onerror=alert(1)>',
          type_name: 'research',
          run_state: 'running',
          model: '<script>evil()</script>',
          steps: 3,
          tool_calls: 6,
          burn_tokens: 15_000,
          peak_context: 25_000,
          cache_hit_pct: 57.1,
          started_at_ms: Date.now() - 60_000,
          updated_at_ms: Date.now() - 5_000,
        },
      ],
    },
    totals: {
      base_context: 20_000,
      current_context: 81_200,
      session_growth: 61_200,
      uncached_input_tokens: 55_000,
      output_tokens: 5_000,
      cache_hit_pct: 78.2,
      tokens_saved_by_cache: 190_000,
    },
    optimum: { score: 95, state: 'ok', label: 'Tiếp tục', reason: 'Ổn định' },
    token_trend: { trend_label: 'Ổn định', mean_tokens: 20_000 },
    steps: [],
    turns: [],
    tools: [],
    skills: [],
  };

  let activePayload = subPayload;
  let pollFn = null;
  const elements = new Map();
  const activeTimers = [];

  function makeClassList() {
    const set = new Set();
    return {
      add: (...cls) => cls.forEach((c) => set.add(c)),
      remove: (...cls) => cls.forEach((c) => set.delete(c)),
      toggle: (c, force) => {
        if (force === undefined) { set.has(c) ? set.delete(c) : set.add(c); }
        else if (force) set.add(c);
        else set.delete(c);
      },
      contains: (c) => set.has(c),
    };
  }

  function makeEl(id = '', dataset = {}) {
    const attrs = new Map();
    const listeners = new Map();
    let _innerHTML = '';
    const el = {
      id,
      dataset: { ...dataset },
      style: { props: new Map(), setProperty(k, v) { this.props.set(k, String(v)); }, removeProperty(k) { this.props.delete(k); } },
      hidden: false, disabled: false, open: false, value: '', textContent: '', title: '', scrollTop: 0, children: [], className: '',
      setAttribute(k, v) { attrs.set(k, String(v)); },
      getAttribute(k) { return attrs.get(k) ?? null; },
      addEventListener(type, fn) { if (!listeners.has(type)) listeners.set(type, []); listeners.get(type).push(fn); },
      dispatch(type, targetEl = el) { for (const fn of listeners.get(type) || []) fn({ target: targetEl }); },
      querySelectorAll() { return el.children; },
      querySelector() { return null; },
      closest(sel) {
        if (sel === '[data-lang]' && el.dataset.lang) return el;
        if (sel === '[data-view-mode]' && el.dataset.viewMode) return el;
        if (sel === '[data-compact-tab]' && el.dataset.compactTab) return el;
        if (sel === '.tab-btn' && el.dataset.tab) return el;
        if (sel === '[data-open-subagents]' && el.dataset.openSubagents) return el;
        return null;
      },
      focus() {}, select() {}, scrollIntoView() {}, contains() { return false; },
    };
    el.classList = makeClassList();
    Object.defineProperty(el, 'innerHTML', {
      get() { return _innerHTML; },
      set(v) {
        _innerHTML = String(v ?? '');
        for (const m of _innerHTML.matchAll(/\bid="([A-Za-z0-9_-]+)"/g)) {
          if (!elements.has(m[1])) elements.set(m[1], makeEl(m[1]));
        }
      },
    });
    if (id) elements.set(id, el);
    return el;
  }

  const ids = [
    'liveDot', 'liveRunBadge', 'viewModeBar', 'modelBadge', 'btnRefresh', 'stateBanner', 'appView',
    'compactView', 'compactHeader', 'compactMetaBar', 'compactIdleBadge', 'compactBar',
    'compactCols', 'compactTabsBar', 'compactTabOverviewBtn', 'compactTabSkillsBtn',
    'compactTabSubagentsBtn', 'compactSkillsPanel', 'compactSubagentsPanel', 'compactIdleHint',
    'compactFooterHint', 'btnCopyHandoffCompact', 'btnGoDetail', 'detailView', 'statusHeader',
    'statusRing', 'statusHeroInfo', 'statusBody', 'btnCopyHandoff', 'copyFeedback', 'copyFallbackBox',
    'accDetails', 'trendBadge', 'chartSvgHost', 'chartTip', 'detailCompactions', 'tabsBar',
    'tabSkillsBtn', 'tabSubagentsBtn', 'tabPanel', 'settingsMeta', 'inpPerfWarn', 'inpPerfCrit',
    'btnApplyThresholds', 'btnResetThresholds', 'settingsMsg', 'themeModeBar', 'accentPresetBar',
    'inpAccentColor', 'inpColorCache', 'inpColorNew', 'inpColorOut', 'btnResetAppearance',
    'langBar', 'accHistory', 'accSettings',
  ];
  for (const id of ids) makeEl(id);

  const btnLangEn = makeEl('', { lang: 'en' });
  const btnLangVi = makeEl('', { lang: 'vi' });
  elements.get('langBar').children = [btnLangEn, btnLangVi];

  const compactTabOverviewBtn = elements.get('compactTabOverviewBtn');
  compactTabOverviewBtn.dataset.compactTab = 'overview';
  const compactTabSkillsBtn = elements.get('compactTabSkillsBtn');
  compactTabSkillsBtn.dataset.compactTab = 'skills';
  const compactTabSubagentsBtn = elements.get('compactTabSubagentsBtn');
  compactTabSubagentsBtn.dataset.compactTab = 'subagents';
  elements.get('compactTabsBar').children = [compactTabOverviewBtn, compactTabSkillsBtn, compactTabSubagentsBtn];

  const tabSubagentsBtn = elements.get('tabSubagentsBtn');
  tabSubagentsBtn.dataset.tab = 'subagents';
  elements.get('tabsBar').children = [tabSubagentsBtn];

  const sandbox = {
    window: {
      sidecar: {
        conversationId: VALID_UUID,
        async fetch(url) {
          if (String(url).includes('/api/preferences')) return { ok: true, async json() { return { ok: true, preferences: {} }; } };
          return { ok: true, async json() { return activePayload; } };
        },
      },
      matchMedia: () => ({ matches: false, addEventListener() {} }),
    },
    document: {
      hidden: false, activeElement: null, documentElement: makeEl('html'), body: makeEl('body'), head: makeEl('head'),
      getElementById: (id) => elements.get(id) || null,
      querySelectorAll: () => [],
      createElement: () => makeEl(),
    },
    location: { search: '' },
    localStorage: { getItem: () => null, setItem() {}, removeItem() {} },
    navigator: { clipboard: { async writeText() {} } },
    getComputedStyle: () => ({ getPropertyValue: () => '', backgroundColor: '' }),
    setInterval: (fn) => { pollFn = fn; return 1; },
    setTimeout: (fn, ms) => { const id = setTimeout(fn, Math.min(Number(ms) || 0, 5)); activeTimers.push(id); return id; },
    clearTimeout: (id) => clearTimeout(id),
    URLSearchParams, Date, Math, Number, String, Boolean, Array, Set, Map, Object, JSON,
  };
  sandbox.globalThis = sandbox;

  try {
    vm.runInNewContext(scriptBody, sandbox);
    await new Promise((r) => setTimeout(r, 25));

    // 1. waiting_subagent badge visible & Idle suppressed
    const liveBadge = elements.get('liveRunBadge');
    assert.equal(liveBadge.hidden, false);
    assert.match(liveBadge.textContent, /Chờ subagent \(1\)/);
    assert.equal(elements.get('compactIdleBadge').hidden, true);
    assert.equal(elements.get('idleBadge').hidden, true);
    assert.equal(elements.get('compactIdleHint').hidden, true);
    assert.equal(elements.get('idleHint').hidden, true);

    // 2. Compact summary + tab visible with Tree Burn & XSS escaped
    assert.equal(compactTabSubagentsBtn.hidden, false);
    assert.equal(compactTabSubagentsBtn.textContent, 'Subagents (2)');
    assert.match(elements.get('compactCols').innerHTML, /compact-subagents-line/);
    assert.match(elements.get('compactCols').innerHTML, /Subagents \(2\)/);

    elements.get('compactTabsBar').dispatch('click', compactTabSubagentsBtn);
    assert.equal(elements.get('compactSubagentsPanel').hidden, false);
    const panelHtml = elements.get('compactSubagentsPanel').innerHTML;
    assert.match(panelHtml, /DeepInvestigator/);
    assert.match(panelHtml, /subagent-depth-2/);
    assert.match(panelHtml, /100\.0K/);
    assert.doesNotMatch(panelHtml, /<img\b|<script\b/i);
    assert.match(panelHtml, /&lt;img src=x onerror=alert\(1\)&gt;/);
    assert.match(panelHtml, /&lt;script&gt;evil\(\)&lt;\/script&gt;/);

    // 3. Detail tab renders subagents
    elements.get('tabsBar').dispatch('click', tabSubagentsBtn);
    assert.match(elements.get('tabPanel').innerHTML, /DeepInvestigator/);
    assert.match(elements.get('tabPanel').innerHTML, /subagent-depth-2/);

    // 4. EN toggle translates liveRunBadge
    elements.get('langBar').dispatch('click', btnLangEn);
    assert.match(liveBadge.textContent, /Waiting subagent \(1\)/);

    // 5. Transition waiting_subagent -> idle resumes Idle badge
    activePayload = {
      ...subPayload,
      live_state: { ...subPayload.live_state, effective_run_state: 'idle', active_subagents: 0 },
      subagents: { ...subPayload.subagents, running_count: 0, idle_count: 2 },
    };
    pollFn();
    await new Promise((r) => setTimeout(r, 25));
    assert.equal(liveBadge.textContent, 'Idle');
    assert.equal(elements.get('compactIdleBadge').hidden, false);

    // 6. Switch to new 0-subagent session with offline RPC -> hides badge, hides Compact tab, resets compactTab
    activePayload = {
      ...subPayload,
      session_id: '99999999-9999-4999-8999-999999999999',
      live_state: { available: false, run_state: 'unknown', effective_run_state: 'unknown', active_subagents: 0, update_time: '', parent_conversation_id: '' },
      subagents: { available: false, source: 'rpc', total: 0, running_count: 0, cancelling_count: 0, idle_count: 0, truncated: false, total_burn_tokens: 0, tree_burn_tokens: 60_000, total_tokens: 0, total_steps: 0, total_tool_calls: 0, distinct_models: [], items: [] },
    };
    pollFn();
    await new Promise((r) => setTimeout(r, 25));
    assert.equal(liveBadge.hidden, true);
    assert.equal(compactTabSubagentsBtn.hidden, true);
    assert.equal(elements.get('compactCols').hidden, false, 'compactTab must reset to overview on 0-subagent session');
    assert.doesNotMatch(elements.get('compactCols').innerHTML, /compact-subagents-line/);

    // 7. running and cancelling badges + Idle suppression + degenerate { total: 2, items: [] } guard
    activePayload = {
      ...subPayload,
      live_state: { ...subPayload.live_state, available: true, run_state: 'running', effective_run_state: 'running', active_subagents: 0 },
      subagents: { ...subPayload.subagents, total: 2, items: [] },
    };
    pollFn();
    await new Promise((r) => setTimeout(r, 25));
    assert.equal(liveBadge.textContent, 'Running');
    assert.equal(elements.get('compactIdleBadge').hidden, true);
    assert.doesNotMatch(elements.get('compactCols').innerHTML, /compact-subagents-line/);

    activePayload = {
      ...subPayload,
      live_state: { ...subPayload.live_state, available: true, run_state: 'cancelling', effective_run_state: 'cancelling', active_subagents: 0 },
      subagents: { ...subPayload.subagents, total: 0, items: [] },
    };
    pollFn();
    await new Promise((r) => setTimeout(r, 25));
    assert.equal(liveBadge.textContent, 'Cancelling');
    assert.equal(elements.get('compactIdleBadge').hidden, true);
  } finally {
    activeTimers.forEach((id) => clearTimeout(id));
  }
});

test('Slice 2 audit regressions: ignore parentConversationId/rootConversationId, respect maxDepth2Parents=0, and reject JSON arrays from RPC', async () => {
  const childId = 'aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa';
  const parentId = 'bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb';
  const rootId = 'cccccccc-cccc-4ccc-8ccc-cccccccccccc';
  const d2Id = 'dddddddd-dddd-4ddd-8ddd-dddddddddddd';

  // Important #1: parentConversationId / rootConversationId / foo_conversation_id must NOT be extracted as child ID
  const jsonl = makeJsonl([
    { step_index: 0, source: 'USER_EXPLICIT', type: 'USER_INPUT', created_at: '2026-12-22T13:00:00Z', content: '<USER_REQUEST>Test</USER_REQUEST>' },
    {
      step_index: 1,
      source: 'MODEL',
      type: 'PLANNER_RESPONSE',
      created_at: '2026-12-22T13:00:05Z',
      model: 'gemini-4-neon-xhigh',
      input_tokens: 10_000,
      cache_read_tokens: 0,
      output_tokens: 100,
      tool_calls: [{ name: 'invoke_subagent', args: { TypeName: 'research', Role: 'Clean Auditor' } }],
    },
    {
      step_index: 2,
      source: 'MODEL',
      type: 'GENERIC',
      created_at: '2026-12-22T13:00:06Z',
      content: JSON.stringify({
        parentConversationId: parentId,
        rootConversationId: rootId,
        other_conversation_id: d2Id,
        conversationId: childId,
      }),
    },
  ]);
  const rep = analyzeTranscriptText(jsonl, VALID_UUID, TEST_CONFIG);
  assert.equal(rep.subagent_invocations.length, 1);
  assert.equal(rep.subagent_invocations[0].conversation_id, childId);

  // Minor #1: maxDepth2Parents: 0 disables depth-2 expansion
  let d2Queried = false;
  const treeNoD2 = await collectSubagentTree(rootId, {
    maxDepth2Parents: 0,
    fetchChildren: async (pid) => {
      if (pid === rootId) return [{ id: childId, run_state: 'idle', create_time: '2026-12-22T13:00:00Z', update_time: '2026-12-22T13:01:00Z' }];
      d2Queried = true;
      return [{ id: d2Id, run_state: 'running', create_time: '2026-12-22T13:01:00Z', update_time: '2026-12-22T13:02:00Z' }];
    },
    readChildReport: async () => null,
  });
  assert.equal(d2Queried, false);
  assert.equal(treeNoD2.total, 1);

  // Minor #8: array JSON response from RPC returns null cleanly
  const env = { ANTIGRAVITY_LS_ADDRESS: '127.0.0.1:41234', ANTIGRAVITY_CSRF_TOKEN: 'tok' };
  const arrMeta = await fetchConversationMeta(childId, {
    env,
    fetchImpl: async () => ({ ok: true, async json() { return []; } }),
  });
  assert.equal(arrMeta, null);
  const arrKids = await fetchChildConversations(childId, {
    env,
    fetchImpl: async () => ({ ok: true, async json() { return []; } }),
  });
  assert.equal(arrKids, null);
});

test('Slice 2.1: wall-clock elapsed timer, tree activity totals, compact burn label, single-turn runway clarity, and timing parity', async () => {
  const { buildHealthSummary } = await import('../skills/session-health/scripts/check_health.mjs');
  const baseReport = analyzeTranscriptText(
    makeJsonl([
      { step_index: 0, type: 'USER_INPUT', created_at: '2026-12-22T13:00:00Z', content: 'Test timing' },
      { step_index: 1, type: 'PLANNER_RESPONSE', model: 'gemini-4-neon-xhigh', created_at: '2026-12-22T13:05:30Z', input_tokens: 20_000, cache_read_tokens: 0, output_tokens: 1_000 },
    ]),
    VALID_UUID,
    TEST_CONFIG,
  );

  // 1. Backend & CLI timing parity
  const summary = buildHealthSummary(
    baseReport,
    {
      title: 'Timing Parity',
      run_state: 'idle',
      create_time: '2026-12-22T13:00:00Z',
      update_time: '2026-12-22T13:05:30Z',
      parent_conversation_id: '',
    },
    null,
  );
  assert.equal(summary.live_state.create_time, '2026-12-22T13:00:00Z');
  assert.equal(summary.first_timestamp, baseReport.first_timestamp);
  assert.equal(summary.last_timestamp, baseReport.last_timestamp);
  assert.equal(summary.duration_seconds, 330);

  const mainSrc = readFileSync(new URL('../sidecars/pulse/main.mjs', import.meta.url), 'utf8');
  assert.match(mainSrc, /create_time:\s*liveMeta\?\.create_time\s*\|\|\s*''/);

  // 2. VM DOM harness for Slice 2.1 UX polish
  const html = readFileSync(new URL('../sidecars/pulse/index.html', import.meta.url), 'utf8');
  const scriptBody = html.match(/<script>([\s\S]*?)<\/script>/i)[1];

  const baseStartSec = Math.floor(Date.now() / 1000) - 240; // 4m ago
  const basePayload = {
    ok: true,
    session_id: VALID_UUID,
    title: 'Boost Polish',
    title_source: 'api',
    primary_model: 'gemini-4-neon-xhigh',
    last_model: 'gemini-4-neon-xhigh',
    models: [{ model: 'gemini-4-neon-xhigh' }],
    context_window: 1_000_000,
    ctx_window_pct: 9.5,
    perf_warn: 150_000,
    perf_crit: 300_000,
    config_perf_warn: 150_000,
    config_perf_crit: 300_000,
    first_timestamp: baseStartSec,
    last_timestamp: baseStartSec + 100,
    last_step_timestamp: baseStartSec + 100,
    duration_seconds: 100,
    user_turn_count: 1,
    model_step_count: 8,
    tool_call_count: 17,
    error_count: 0,
    cache_miss_count: 0,
    tokens_reloaded_by_miss: 0,
    model_switch_count: 0,
    cache_miss_events: [],
    compaction_count: 0,
    compactions: [],
    orchestrator: { enabled: false, active_phase: '', handoff_count: 0, planner: null, executor: null },
    runway: {
      status: 'projected',
      avg_growth_per_turn: 74_900,
      sample_turns: 1,
      tokens_to_warn: 55_200,
      tokens_to_crit: 205_200,
      turns_to_warn: 1,
      turns_to_crit: 3,
    },
    live_state: {
      available: true,
      run_state: 'idle',
      effective_run_state: 'waiting_subagent',
      active_subagents: 1,
      create_time: new Date(baseStartSec * 1000).toISOString(),
      update_time: new Date((baseStartSec + 120) * 1000).toISOString(),
      parent_conversation_id: '',
    },
    subagents: {
      available: true,
      source: 'rpc',
      total: 2,
      running_count: 1,
      cancelling_count: 0,
      idle_count: 1,
      truncated: false,
      total_burn_tokens: 40_000,
      tree_burn_tokens: 100_000,
      total_tokens: 90_000,
      total_steps: 7,
      total_tool_calls: 9,
      distinct_models: ['gemini-4-neon-xhigh'],
      items: [
        {
          id: '22222222-2222-4222-8222-222222222222',
          parent_id: VALID_UUID,
          depth: 1,
          label: 'DeepInvestigator',
          type_name: 'self',
          run_state: 'running',
          model: 'gemini-4-neon-xhigh',
          steps: 7,
          tool_calls: 9,
          burn_tokens: 40_000,
          peak_context: 60_000,
          cache_hit_pct: 62,
          started_at_ms: baseStartSec * 1000 + 15_000,
          updated_at_ms: baseStartSec * 1000 + 180_000,
        },
      ],
    },
    totals: {
      base_context: 19_900,
      current_context: 94_800,
      session_growth: 74_900,
      uncached_input_tokens: 55_000,
      output_tokens: 5_000,
      cache_hit_pct: 69,
      tokens_saved_by_cache: 190_000,
    },
    optimum: { score: 67, state: 'ok', label: 'Tiếp tục', reason: 'Ổn định' },
    token_trend: { trend_label: 'Ổn định', mean_tokens: 20_000 },
    steps: [],
    turns: [{ turn_index: 1, timestamp: baseStartSec, step_count: 8, total_tokens: 60_000, text: '/boost test' }],
    tools: [],
    skills: [],
  };

  let activePayload = basePayload;
  let pollFn = null;
  let fakeNowMs = (baseStartSec + 240) * 1000;
  const elements = new Map();
  const activeTimers = [];

  function makeClassList() {
    const set = new Set();
    return {
      add: (...cls) => cls.forEach((c) => set.add(c)),
      remove: (...cls) => cls.forEach((c) => set.delete(c)),
      toggle: (c, force) => {
        if (force === undefined) { set.has(c) ? set.delete(c) : set.add(c); }
        else if (force) set.add(c);
        else set.delete(c);
      },
      contains: (c) => set.has(c),
    };
  }

  function makeEl(id = '', dataset = {}) {
    const attrs = new Map();
    const listeners = new Map();
    let _innerHTML = '';
    const el = {
      id,
      dataset: { ...dataset },
      style: { props: new Map(), setProperty(k, v) { this.props.set(k, String(v)); }, removeProperty(k) { this.props.delete(k); } },
      hidden: false, disabled: false, open: false, value: '', textContent: '', title: '', scrollTop: 0, children: [], className: '',
      setAttribute(k, v) { attrs.set(k, String(v)); },
      getAttribute(k) { return attrs.get(k) ?? null; },
      addEventListener(type, fn) { if (!listeners.has(type)) listeners.set(type, []); listeners.get(type).push(fn); },
      dispatch(type, targetEl = el) { for (const fn of listeners.get(type) || []) fn({ target: targetEl }); },
      querySelectorAll() { return el.children; },
      querySelector() { return null; },
      closest(sel) {
        if (sel === '[data-lang]' && el.dataset.lang) return el;
        return null;
      },
      focus() {}, select() {}, scrollIntoView() {}, contains() { return false; },
    };
    el.classList = makeClassList();
    Object.defineProperty(el, 'innerHTML', {
      get() { return _innerHTML; },
      set(v) {
        _innerHTML = String(v ?? '');
        for (const m of _innerHTML.matchAll(/\bid="([A-Za-z0-9_-]+)"/g)) {
          if (!elements.has(m[1])) elements.set(m[1], makeEl(m[1]));
        }
      },
    });
    if (id) elements.set(id, el);
    return el;
  }

  for (const id of [
    'liveDot', 'liveRunBadge', 'viewModeBar', 'modelBadge', 'btnRefresh', 'stateBanner', 'appView',
    'compactView', 'compactHeader', 'compactMetaBar', 'compactIdleBadge', 'compactBar',
    'compactCols', 'compactTabsBar', 'compactTabOverviewBtn', 'compactTabSkillsBtn',
    'compactTabSubagentsBtn', 'compactSkillsPanel', 'compactSubagentsPanel', 'compactIdleHint',
    'compactFooterHint', 'btnCopyHandoffCompact', 'btnGoDetail', 'detailView', 'statusHeader',
    'statusRing', 'statusHeroInfo', 'statusBody', 'btnCopyHandoff', 'copyFeedback', 'copyFallbackBox',
    'accDetails', 'trendBadge', 'chartSvgHost', 'chartTip', 'detailCompactions', 'tabsBar',
    'tabSkillsBtn', 'tabSubagentsBtn', 'tabPanel', 'settingsMeta', 'inpPerfWarn', 'inpPerfCrit',
    'btnApplyThresholds', 'btnResetThresholds', 'settingsMsg', 'themeModeBar', 'accentPresetBar',
    'inpAccentColor', 'inpColorCache', 'inpColorNew', 'inpColorOut', 'btnResetAppearance',
    'langBar', 'accHistory', 'accSettings',
  ]) makeEl(id);

  const btnLangEn = makeEl('', { lang: 'en' });
  const btnLangVi = makeEl('', { lang: 'vi' });
  elements.get('langBar').children = [btnLangEn, btnLangVi];

  const FakeDate = function (...args) {
    return args.length ? new Date(...args) : new Date(fakeNowMs);
  };
  FakeDate.now = () => fakeNowMs;
  FakeDate.parse = Date.parse;

  const sandbox = {
    window: {
      sidecar: {
        conversationId: VALID_UUID,
        async fetch(url) {
          if (String(url).includes('/api/preferences')) return { ok: true, async json() { return { ok: true, preferences: {} }; } };
          return { ok: true, async json() { return activePayload; } };
        },
      },
      matchMedia: () => ({ matches: false, addEventListener() {} }),
    },
    document: {
      hidden: false, activeElement: null, documentElement: makeEl('html'), body: makeEl('body'), head: makeEl('head'),
      getElementById: (id) => elements.get(id) || null,
      querySelectorAll: () => [],
      createElement: () => makeEl(),
    },
    location: { search: '' },
    localStorage: { getItem: () => null, setItem() {}, removeItem() {} },
    navigator: { clipboard: { async writeText() {} } },
    getComputedStyle: () => ({ getPropertyValue: () => '', backgroundColor: '' }),
    setInterval: (fn) => { pollFn = fn; return 1; },
    setTimeout: (fn, ms) => { const id = setTimeout(fn, Math.min(Number(ms) || 0, 5)); activeTimers.push(id); return id; },
    clearTimeout: (id) => clearTimeout(id),
    URLSearchParams, Date: FakeDate, Math, Number, String, Boolean, Array, Set, Map, Object, JSON,
  };
  sandbox.globalThis = sandbox;

  try {
    vm.runInNewContext(scriptBody, sandbox);
    await new Promise((r) => setTimeout(r, 25));

    // A. Active 1-turn waiting_subagent: live timer visible with elapsed-active, Idle suppressed
    const compactElapsed = elements.get('compactElapsedBadge');
    const detailElapsed = elements.get('elapsedBadge');
    assert.ok(compactElapsed && detailElapsed);
    assert.equal(compactElapsed.hidden, false);
    assert.equal(detailElapsed.hidden, false);
    assert.equal(compactElapsed.className, 'pill elapsed-active');
    assert.equal(compactElapsed.textContent, 'Chạy: 4p');
    assert.equal(elements.get('compactIdleBadge').hidden, true);

    // Tick advances live elapsed timer
    fakeNowMs += 35_000;
    pollFn();
    await new Promise((r) => setTimeout(r, 15));
    assert.equal(compactElapsed.textContent, 'Chạy: 4p35s');

    // Tree activity in Compact & Detail + Compact Burn label + Runway 1-turn clarity (VI)
    assert.match(elements.get('compactMetaBar').innerHTML, /8 \(\+7 sub\) bước · 17 \(\+9 sub\) tools/);
    assert.match(elements.get('statusBody').innerHTML, /Sub \+7 bước \/ \+9 tools/);
    assert.match(elements.get('compactCols').innerHTML, /Đốt \+40\.0K/);
    assert.match(elements.get('compactCols').innerHTML, /\(1 lượt mẫu\)/);

    // Switch to EN
    elements.get('langBar').dispatch('click', btnLangEn);
    assert.equal(compactElapsed.textContent, 'Run: 4m35s');
    assert.match(elements.get('compactMetaBar').innerHTML, /8 \(\+7 sub\) steps · 17 \(\+9 sub\) tools/);
    assert.match(elements.get('statusBody').innerHTML, /Sub \+7 steps \/ \+9 tools/);
    assert.match(elements.get('compactCols').innerHTML, /Burn \+40\.0K/);
    assert.match(elements.get('compactCols').innerHTML, /\(1-turn est\.\)/);

    // B. Completed 1-turn idle (39m38s) — ignores stale future live_state.update_time (e.g., rename/archive)
    const startSec = 1_797_945_067;
    const subEndMs = (startSec + 2378) * 1000; // 39m38s
    fakeNowMs = (startSec + 2500) * 1000;
    activePayload = {
      ...basePayload,
      first_timestamp: startSec,
      last_timestamp: startSec + 2000,
      last_step_timestamp: startSec + 2000,
      live_state: {
        ...basePayload.live_state,
        effective_run_state: 'idle',
        active_subagents: 0,
        update_time: new Date((startSec + 9999) * 1000).toISOString(),
      },
      subagents: {
        ...basePayload.subagents,
        running_count: 0,
        idle_count: 1,
        items: [{ ...basePayload.subagents.items[0], run_state: 'idle', updated_at_ms: subEndMs }],
      },
      turns: [{ turn_index: 1, timestamp: startSec, step_count: 8, total_tokens: 60_000, text: '/boost test' }],
      runway: { ...basePayload.runway, sample_turns: 3 },
    };
    elements.get('langBar').dispatch('click', btnLangVi);
    pollFn();
    await new Promise((r) => setTimeout(r, 25));
    assert.equal(compactElapsed.className, 'pill elapsed-pill');
    assert.equal(compactElapsed.textContent, 'Chạy: 39p38s');
    assert.equal(elements.get('compactIdleBadge').hidden, false);
    assert.doesNotMatch(elements.get('compactCols').innerHTML, /\(1 lượt mẫu\)/, 'sample_turns >= 2 must not append 1-turn suffix');

    elements.get('langBar').dispatch('click', btnLangEn);
    assert.equal(compactElapsed.textContent, 'Run: 39m38s');
    assert.doesNotMatch(elements.get('compactCols').innerHTML, /\(1-turn est\.\)/);

    // C. Completed multi-turn idle (2 turns): shows Last turn with total session span in tooltip
    activePayload = {
      ...activePayload,
      user_turn_count: 2,
      turns: [
        { turn_index: 1, timestamp: startSec, step_count: 4, total_tokens: 30_000, text: 'First' },
        { turn_index: 2, timestamp: startSec + 1800, step_count: 4, total_tokens: 30_000, text: 'Second' },
      ],
      last_timestamp: startSec + 2400,
      last_step_timestamp: startSec + 2400,
      subagents: { ...activePayload.subagents, total: 0, total_steps: 0, total_tool_calls: 0, items: [] },
    };
    elements.get('langBar').dispatch('click', btnLangVi);
    pollFn();
    await new Promise((r) => setTimeout(r, 25));
    assert.equal(compactElapsed.textContent, 'Lượt cuối: 10p');
    assert.match(compactElapsed.title, /Tổng phiên:\s*40p/);
    assert.doesNotMatch(elements.get('compactMetaBar').innerHTML, /\(\+\d+ sub\)/);

    elements.get('langBar').dispatch('click', btnLangEn);
    assert.equal(compactElapsed.textContent, 'Last turn: 10m');
    assert.match(compactElapsed.title, /Total session:\s*40m/);

    // D. Zero/missing timestamps hide elapsed badge cleanly
    activePayload = {
      ...activePayload,
      first_timestamp: 0,
      last_timestamp: 0,
      last_step_timestamp: 0,
      turns: [],
      live_state: { ...activePayload.live_state, create_time: '', update_time: '' },
    };
    pollFn();
    await new Promise((r) => setTimeout(r, 25));
    assert.equal(compactElapsed.hidden, true);
    assert.equal(detailElapsed.hidden, true);
  } finally {
    activeTimers.forEach((id) => clearTimeout(id));
  }
});
