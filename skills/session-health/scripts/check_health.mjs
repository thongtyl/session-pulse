// Pure Node.js read-only CLI helper for the /session-health skill.
// Reuses sidecars/pulse/analyzer.mjs and config.json as the single source of truth
// so Side Panel and /session-health always report identical Pure Token metrics.

import { realpathSync } from 'node:fs';
import { access, lstat } from 'node:fs/promises';
import { homedir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import {
  analyzeTranscriptFile,
  collectSubagentTree,
  computeEffectiveRunState,
  fetchChildConversations,
  fetchConversationMeta,
  isValidConversationId,
  loadConfig,
} from '../../../sidecars/pulse/analyzer.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const DEFAULT_CONFIG_PATH = resolve(HERE, '../../../sidecars/pulse/config.json');

async function findTranscript(conversationId, geminiDir) {
  const sources = [
    { name: 'antigravity', dir: join(geminiDir, 'antigravity', 'brain') },
    { name: 'antigravity-cli', dir: join(geminiDir, 'antigravity-cli', 'brain') },
  ];
  for (const src of sources) {
    const candidate = join(src.dir, conversationId, '.system_generated', 'logs', 'transcript.jsonl');
    try {
      await access(candidate);
      return { path: candidate, source: src.name };
    } catch {
      // try next source
    }
  }
  return null;
}

function getActionRecommendation(perfZone, optState, compactionPending = false) {
  if (compactionPending && perfZone === 'green') {
    return 'Đã /compact xong — ngữ cảnh hiện ở mức tạm tính nhẹ (~), tiếp tục làm việc bình thường (số thực sẽ tự khớp ở lượt kế).';
  }
  if (perfZone === 'red') {
    return 'Ngữ cảnh đã quá tải — nên lưu handoff ngay khi cache còn nóng và mở phiên chat mới để giữ chất lượng cao.';
  }
  if (optState === 'new') {
    return 'Hiệu suất phiên đang suy giảm mạnh (cache thấp/phiên dài) — nên lưu handoff ngay khi cache còn nóng và mở phiên chat mới.';
  }
  if (perfZone === 'yellow') {
    return 'Ngữ cảnh đang ở mức cao — cân nhắc chạy /compact hoặc lưu handoff trước khi nghỉ lâu (lúc cache còn nóng).';
  }
  if (optState === 'near') {
    return 'Hiệu suất phiên bắt đầu giảm (cache thấp/nạp mới nhiều) — cân nhắc chạy /compact hoặc lưu handoff trước khi nghỉ lâu (lúc cache còn nóng).';
  }
  return 'Ngữ cảnh đang nhẹ — tiếp tục làm việc thoải mái.';
}

export function buildHealthSummary(report, apiMetaOrTitle = null, subagents = null) {
  const totals = report.totals || {};
  const opt = report.optimum || {};
  const steps = Array.isArray(report.steps) ? report.steps : [];
  const metaObj = apiMetaOrTitle && typeof apiMetaOrTitle === 'object' ? apiMetaOrTitle : null;
  const apiTitle = typeof apiMetaOrTitle === 'string'
    ? apiMetaOrTitle
    : (metaObj && typeof metaObj.title === 'string' && metaObj.title ? metaObj.title : null);
  const parentBurn =
    (Number(totals.uncached_input_tokens) || 0) +
    (Number(totals.output_tokens) || 0);
  const normalizedSubagents = subagents && typeof subagents === 'object'
    ? {
        ...subagents,
        tree_burn_tokens: parentBurn + (Number(subagents.total_burn_tokens) || 0),
      }
    : {
        available: false,
        source: 'rpc',
        total: 0,
        running_count: 0,
        cancelling_count: 0,
        idle_count: 0,
        truncated: false,
        total_burn_tokens: 0,
        tree_burn_tokens: parentBurn,
        total_tokens: 0,
        total_steps: 0,
        total_tool_calls: 0,
        distinct_models: [],
        items: [],
      };
  const effectiveRunState = computeEffectiveRunState(metaObj?.run_state, normalizedSubagents);
  const activeSubagents =
    (Number(normalizedSubagents.running_count) || 0) +
    (Number(normalizedSubagents.cancelling_count) || 0);
  const liveState = {
    available: Boolean(metaObj),
    run_state: metaObj ? metaObj.run_state || 'unknown' : 'unknown',
    effective_run_state: effectiveRunState,
    active_subagents: activeSubagents,
    create_time: metaObj?.create_time || '',
    update_time: metaObj?.update_time || '',
    parent_conversation_id: metaObj?.parent_conversation_id || '',
  };

  const usageSteps = steps.filter((s) => s.has_usage);
  const growingSteps = usageSteps.filter((s) => s.delta_context > 0);
  const candidateSteps = growingSteps.length > 0 ? growingSteps : usageSteps;

  const topHeavySteps = candidateSteps
    .slice()
    .sort((a, b) =>
      (b.delta_context - a.delta_context) ||
      (b.uncached_input_tokens - a.uncached_input_tokens) ||
      (b.total_tokens - a.total_tokens),
    )
    .slice(0, 3)
    .map((s) => ({
      step_index: s.step_index,
      turn_index: s.turn_index,
      input_tokens: s.input_tokens,
      delta_context: s.delta_context,
      uncached_input_tokens: s.uncached_input_tokens,
      cached_tokens: s.cached_tokens,
      output_tokens: s.output_tokens,
      cache_hit_rate: s.cache_hit_rate,
      tools: (s.tool_details || []).map((td) => (td.summary ? `${td.name}: ${td.summary}` : td.name)),
    }));

  const topTools = (Array.isArray(report.tools) ? report.tools : []).slice(0, 5);
  const skills = Array.isArray(report.skills) ? report.skills : [];
  const latestTurnSkills = Array.isArray(report.latest_turn_skills)
    ? Array.from(new Set(report.latest_turn_skills))
    : Array.from(new Set(skills.filter((s) => s && s.in_latest_turn).map((s) => s.name)));
  const missEvents = Array.isArray(report.cache_miss_events) ? report.cache_miss_events : [];
  const distinctModels = [];
  for (const s of steps) {
    if (s.model && s.model !== 'unknown' && !distinctModels.includes(s.model)) {
      distinctModels.push(s.model);
    }
  }

  return {
    ok: true,
    session_id: report.session_id,
    title: apiTitle || report.title,
    title_source: apiTitle ? 'api' : 'transcript',
    active_model: report.last_model || report.primary_model || 'unknown',
    primary_model: report.primary_model || 'unknown',
    models: distinctModels,
    first_timestamp: report.first_timestamp || 0,
    last_timestamp: report.last_timestamp || 0,
    duration_seconds: report.duration_seconds || 0,
    last_step_timestamp: report.last_step_timestamp || 0,
    current_context: totals.current_context || 0,
    is_estimated_context: Boolean(totals.is_estimated_context || report.compaction_pending),
    compaction_pending: Boolean(report.compaction_pending),
    compaction_count: Number(report.compaction_count || 0),
    last_compaction: report.last_compaction || null,
    compactions: Array.isArray(report.compactions) ? report.compactions : [],
    orchestrator: report.orchestrator || {
      enabled: false,
      active_phase: '',
      handoff_count: 0,
      planner: null,
      executor: null,
    },
    runway: report.runway || null,
    context_window: report.context_window || 1_000_000,
    ctx_window_pct: report.ctx_window_pct || 0,
    base_context: totals.base_context || 0,
    session_growth: totals.session_growth || 0,
    peak_context: totals.peak_context || 0,
    perf_warn: report.perf_warn,
    perf_crit: report.perf_crit,
    perf_zone: report.perf_zone || 'green',
    health_score: opt.score ?? 100,
    health_label: opt.label || 'Tiếp tục',
    cache_hit_pct: totals.cache_hit_pct || 0,
    tokens_saved_by_cache: totals.tokens_saved_by_cache || 0,
    cache_miss_count: report.cache_miss_count || 0,
    tokens_reloaded_by_miss: report.tokens_reloaded_by_miss || 0,
    model_switch_count: report.model_switch_count || 0,
    cache_miss_events: missEvents.slice(-5),
    user_turns: report.user_turn_count || 0,
    model_steps: report.model_step_count || 0,
    tool_calls: report.tool_call_count || 0,
    errors: report.error_count || 0,
    top_heavy_steps: topHeavySteps,
    top_tools: topTools,
    skills_count: skills.length,
    latest_turn_skills: latestTurnSkills,
    skills,
    live_state: liveState,
    subagents: normalizedSubagents,
    reason: opt.reason || '',
    recommendation: getActionRecommendation(report.perf_zone, opt.state, Boolean(report.compaction_pending)),
  };
}

async function readSubagentTranscript(childId, baseDir, config) {
  if (!isValidConversationId(childId)) return null;
  const cleanId = childId.trim();
  const sources = [
    join(baseDir, 'antigravity', 'brain'),
    join(baseDir, 'antigravity-cli', 'brain'),
  ];
  for (const dir of sources) {
    const candidate = join(dir, cleanId, '.system_generated', 'logs', 'transcript.jsonl');
    try {
      const st = await lstat(candidate);
      if (!st.isFile() || st.isSymbolicLink() || st.size === 0) continue;
      const rep = await analyzeTranscriptFile(candidate, cleanId, config);
      return rep && rep.ok ? rep : null;
    } catch {
      continue;
    }
  }
  return null;
}

export async function runHealthCheck(
  conversationId,
  { geminiDir, configPath = DEFAULT_CONFIG_PATH, env = process.env } = {},
) {
  if (!isValidConversationId(conversationId)) {
    return { ok: false, error: 'no-conversation' };
  }
  const cleanId = conversationId.trim();
  const baseDir = geminiDir || env?.ANTIGRAVITY_GEMINI_DIR || join(homedir(), '.gemini');
  const found = await findTranscript(cleanId, baseDir);
  if (!found) {
    return { ok: false, error: 'no-transcript', session_id: cleanId };
  }

  const [config, apiMeta] = await Promise.all([
    loadConfig(configPath),
    fetchConversationMeta(cleanId, { env }),
  ]);
  const report = await analyzeTranscriptFile(found.path, cleanId, config);
  if (!report.ok) {
    return report;
  }
  const subagents = await collectSubagentTree(cleanId, {
    fetchChildren: (pid) => fetchChildConversations(pid, { env }),
    readChildReport: (cid) => readSubagentTranscript(cid, baseDir, config),
    parentInvocations: report.subagent_invocations || [],
  });
  return buildHealthSummary(report, apiMeta, subagents);
}

function parseCliConversationId(argv, env) {
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === '--conversation-id') {
      return argv[i + 1] && !argv[i + 1].startsWith('-') ? argv[i + 1] : '';
    }
    if (argv[i].startsWith('--conversation-id=')) {
      return argv[i].slice('--conversation-id='.length);
    }
  }
  if (argv[0] && !argv[0].startsWith('-')) {
    return argv[0];
  }
  return env?.ANTIGRAVITY_CONVERSATION_ID || '';
}

function isExecutedDirectly() {
  if (typeof process.argv[1] !== 'string') return false;
  try {
    return realpathSync(fileURLToPath(import.meta.url)) === realpathSync(resolve(process.argv[1]));
  } catch {
    return import.meta.url === pathToFileURL(resolve(process.argv[1])).href;
  }
}

if (isExecutedDirectly()) {
  const cid = parseCliConversationId(process.argv.slice(2), process.env);
  try {
    const result = await runHealthCheck(cid);
    process.stdout.write(`${JSON.stringify(result, null, 2)}\n`);
    if (!result.ok) process.exitCode = 1;
  } catch (err) {
    process.stdout.write(`${JSON.stringify({ ok: false, error: 'failed', message: err?.code || 'INTERNAL_ERROR' })}\n`);
    process.exitCode = 1;
  }
}
