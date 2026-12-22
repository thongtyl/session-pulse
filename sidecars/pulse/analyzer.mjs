// Pure Node.js transcript analyzer for Session Pulse (100% Pure Token, zero external deps).
// Reads transcript.jsonl content and computes pure token totals, Base Context (Step 1),
// session growth, cache hit rate, performance zone, token trend, and optimum score
// using external config.json thresholds and model context windows.

import { lstat, readdir, readFile, stat } from 'node:fs/promises';
import { basename, join } from 'node:path';

export const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const LOOPBACK_ADDR_RE = /^(localhost|127\.0\.0\.1|\[::1\]):(\d{1,5})$/i;

export const DEFAULT_CONFIG = {
  defaultLang: 'vi',
  perfWarn: 150_000,
  perfCrit: 300_000,
  contextWindows: {
    gemini: 1_000_000,
    claude: 200_000,
    gpt: 200_000,
    default: 1_000_000,
  },
};

export function isValidConversationId(id) {
  return typeof id === 'string' && UUID_RE.test(id.trim());
}

function isSafeLoopbackAddress(addr) {
  const m = LOOPBACK_ADDR_RE.exec(String(addr || '').trim());
  if (!m) return false;
  const port = Number(m[2]);
  return Number.isInteger(port) && port >= 1 && port <= 65535;
}

const RAW_VOICE_XML_RE = /^(?:<USER_REQUEST>\s*)?<(?:voice_instructions|talker_agent_context)\b/i;
const GENERIC_SESSION_TITLE_RE = /^Session\s+[0-9a-f]{8}$/i;
const SUBAGENT_CID_RE = /(?<![A-Za-z0-9_])(?:conversationId|conversation_id)["'\s:=]+([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})/gi;

export function normalizeRunState(raw) {
  const s = String(raw || '').trim().toUpperCase();
  if (s === 'RUN_STATE_RUNNING' || s === 'RUNNING') return 'running';
  if (s === 'RUN_STATE_IDLE' || s === 'IDLE') return 'idle';
  if (s === 'RUN_STATE_CANCELLING' || s === 'CANCELLING') return 'cancelling';
  return 'unknown';
}

function extractSafeApiTitle(annotations, state) {
  const apiTitle = typeof annotations?.title === 'string' ? collapseWs(annotations.title) : '';
  const apiSummary = typeof state?.summary === 'string' ? collapseWs(state.summary) : '';
  const safeTitle = RAW_VOICE_XML_RE.test(apiTitle) ? '' : apiTitle;
  const safeSummary = RAW_VOICE_XML_RE.test(apiSummary) ? '' : apiSummary;
  const rawTitle = safeTitle || safeSummary;
  return rawTitle ? truncate(rawTitle, 120) : '';
}

function normalizeConversationRecord(json, fallbackId = '') {
  const rawId = typeof json?.id === 'string' ? json.id.trim() : '';
  const id = isValidConversationId(rawId) ? rawId : (isValidConversationId(fallbackId) ? fallbackId.trim() : '');
  const rawRunState = typeof json?.state?.runState === 'string' ? json.state.runState.trim() : '';
  const parentRaw = typeof json?.metadata?.parentConversationId === 'string' ? json.metadata.parentConversationId.trim() : '';
  const rootRaw = typeof json?.metadata?.rootConversationId === 'string' ? json.metadata.rootConversationId.trim() : '';
  return {
    id,
    title: extractSafeApiTitle(json?.annotations, json?.state),
    run_state: normalizeRunState(rawRunState),
    raw_run_state: rawRunState,
    create_time: typeof json?.metadata?.createTime === 'string' ? json.metadata.createTime.trim() : '',
    update_time: typeof json?.state?.updateTime === 'string' ? json.state.updateTime.trim() : '',
    parent_conversation_id: isValidConversationId(parentRaw) ? parentRaw : '',
    root_conversation_id: isValidConversationId(rootRaw) ? rootRaw : '',
  };
}

async function callLoopbackConversationRpc(method, payload, { env = process.env, fetchImpl = globalThis.fetch, timeoutMs = 1500 } = {}) {
  const addr = String(env?.ANTIGRAVITY_LS_ADDRESS || '').trim();
  const csrf = String(env?.ANTIGRAVITY_CSRF_TOKEN || '').trim();
  if (!addr || !csrf || !isSafeLoopbackAddress(addr) || typeof fetchImpl !== 'function') {
    return null;
  }

  const controller = typeof AbortController === 'function' ? new AbortController() : null;
  const timer = controller ? setTimeout(() => controller.abort(), Math.max(200, Number(timeoutMs) || 1500)) : null;
  try {
    const res = await fetchImpl(`http://${addr}/product.v1.ConversationService/${method}`, {
      method: 'POST',
      redirect: 'error',
      headers: {
        'Content-Type': 'application/json',
        'Connect-Protocol-Version': '1',
        'x-antigravity-csrf-token': csrf,
      },
      body: JSON.stringify(payload),
      signal: controller ? controller.signal : undefined,
    });
    if (!res || !res.ok) return null;
    const json = await res.json();
    return json && typeof json === 'object' && !Array.isArray(json) ? json : null;
  } catch {
    return null;
  } finally {
    if (timer) clearTimeout(timer);
  }
}

export async function fetchConversationMeta(conversationId, opts = {}) {
  if (!isValidConversationId(conversationId)) return null;
  const cleanId = conversationId.trim();
  const json = await callLoopbackConversationRpc('GetConversation', { conversationId: cleanId }, opts);
  if (!json) return null;
  return normalizeConversationRecord(json, cleanId);
}

export async function fetchConversationTitle(conversationId, opts = {}) {
  const meta = await fetchConversationMeta(conversationId, opts);
  return meta && meta.title ? meta.title : null;
}

export async function fetchChildConversations(
  parentConversationId,
  { env = process.env, fetchImpl = globalThis.fetch, timeoutMs = 1500, pageSize = 50, includeArchived = true } = {},
) {
  if (!isValidConversationId(parentConversationId)) return null;
  const cleanId = parentConversationId.trim();
  const rawSize = Math.trunc(Number(pageSize) || 50);
  const safePageSize = clamp(rawSize, 1, 100);
  const json = await callLoopbackConversationRpc(
    'ListConversations',
    {
      parentConversationId: cleanId,
      pageSize: safePageSize,
      includeArchived: Boolean(includeArchived),
    },
    { env, fetchImpl, timeoutMs },
  );
  if (!json) return null;
  // Proto JSON omits empty repeated fields (`{}` means 0 children).
  const rawList = Array.isArray(json.conversations) ? json.conversations : [];
  const out = [];
  for (const item of rawList) {
    if (!item || typeof item !== 'object') continue;
    const rec = normalizeConversationRecord(item);
    if (!rec.id) continue;
    out.push(rec);
  }
  return out;
}

function normalizeContextWindows(rawWindows) {
  const merged = { ...DEFAULT_CONFIG.contextWindows };
  if (rawWindows && typeof rawWindows === 'object' && !Array.isArray(rawWindows)) {
    for (const [k, v] of Object.entries(rawWindows)) {
      const key = String(k).trim().toLowerCase();
      if (!key || key === '__proto__' || key === 'constructor' || key === 'prototype') continue;
      const n = Number(v);
      const trunc = Number.isFinite(n) ? Math.trunc(n) : 0;
      if (trunc > 0) {
        merged[key] = trunc;
      }
    }
  }
  return merged;
}

function normalizeConfig(config) {
  const rawWarn = Number(config?.perfWarn ?? config?.ctxWarn);
  const rawCrit = Number(config?.perfCrit ?? config?.ctxCrit);
  const warnInt = Number.isFinite(rawWarn) ? Math.trunc(rawWarn) : 0;
  const critInt = Number.isFinite(rawCrit) ? Math.trunc(rawCrit) : 0;
  const perfWarn = warnInt > 0 ? warnInt : DEFAULT_CONFIG.perfWarn;
  const perfCrit = critInt > 0 ? critInt : DEFAULT_CONFIG.perfCrit;
  const rawLang = String(config?.defaultLang || '').trim().toLowerCase();
  const defaultLang = rawLang === 'en' || rawLang === 'vi' ? rawLang : DEFAULT_CONFIG.defaultLang;
  return {
    defaultLang,
    perfWarn,
    perfCrit: Math.max(perfWarn, perfCrit),
    contextWindows: normalizeContextWindows(config?.contextWindows),
  };
}

export async function loadConfig(configPath) {
  try {
    const raw = await readFile(configPath, 'utf8');
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      return structuredClone(DEFAULT_CONFIG);
    }
    return normalizeConfig(parsed);
  } catch {
    return structuredClone(DEFAULT_CONFIG);
  }
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function collapseWs(text) {
  return String(text ?? '').replace(/\s+/g, ' ').trim();
}

function truncate(text, maxLen = 120) {
  const s = String(text ?? '');
  return s.length <= maxLen ? s : s.slice(0, Math.max(0, maxLen - 3)).trimEnd() + '...';
}

function fmtNum(n) {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}K`;
  return String(Math.round(n));
}

function fmtIdleDuration(sec) {
  const s = Math.max(0, Math.floor(Number(sec) || 0));
  const totalMin = Math.floor(s / 60);
  if (totalMin < 1) return '';
  if (totalMin < 60) return `${totalMin}p`;
  const h = Math.floor(totalMin / 60);
  const rem = totalMin % 60;
  return rem > 0 ? `${h}h${rem}p` : `${h}h`;
}

function parseIsoMs(ts) {
  if (!ts) return null;
  const ms = Date.parse(String(ts));
  return Number.isFinite(ms) ? ms : null;
}

function safeNonNegInt(val) {
  const n = Number(val);
  return Number.isFinite(n) && n > 0 ? Math.trunc(n) : 0;
}

function unquoteArg(val) {
  const s = String(val ?? '').trim();
  if (s.length >= 2 && s.startsWith('"') && s.endsWith('"')) {
    return s.slice(1, -1).replace(/\\\\/g, '\\').replace(/\\"/g, '"');
  }
  return s;
}

export function resolveContextWindow(modelName, contextWindows) {
  const table = normalizeContextWindows(contextWindows);
  const fallback = table.default || DEFAULT_CONFIG.contextWindows.default;
  const low = String(modelName || '').trim().toLowerCase();
  if (!low) return fallback;

  if (Object.hasOwn(table, low) && table[low] > 0) {
    return table[low];
  }

  const keys = Object.keys(table)
    .filter((k) => k && k !== 'default' && table[k] > 0)
    .sort((a, b) => b.length - a.length);
  for (const k of keys) {
    if (low.includes(k)) {
      return table[k];
    }
  }
  return fallback;
}

export function computePerfZone(currentContext, perfWarn, perfCrit) {
  if (currentContext >= perfCrit) return 'red';
  if (currentContext >= perfWarn) return 'yellow';
  return 'green';
}

function getPerfAdvice(perfZone) {
  if (perfZone === 'red') {
    return 'Ngữ cảnh đã quá tải — nên lưu Handoff ngay khi cache còn nóng và mở phiên chat mới để tránh suy giảm chất lượng.';
  }
  if (perfZone === 'yellow') {
    return 'Ngữ cảnh đang ở mức cao — theo dõi độ phình và cân nhắc /compact hoặc lưu Handoff trước khi nghỉ lâu (lúc cache còn nóng).';
  }
  return 'Ngữ cảnh đang nhẹ — tiếp tục làm việc thoải mái.';
}

function getPerfZoneLabel(perfZone) {
  if (perfZone === 'red') return 'Ngữ cảnh quá tải';
  if (perfZone === 'yellow') return 'Ngữ cảnh cao';
  return 'Ngữ cảnh nhẹ';
}

function extractQuoteFallback(raw) {
  const marker = /@\[Quote\]\s+is\s+a\s+\[Text Block\]:/i.exec(raw);
  if (!marker) return '';
  const after = raw.slice(marker.index + marker[0].length);
  const stopIdx = after.search(/<\/ADDITIONAL_METADATA>|\r?\n\s*@\[/i);
  const slice = stopIdx !== -1 ? after.slice(0, stopIdx) : after;
  return collapseWs(slice);
}

function hasAudioMedia(media) {
  if (!Array.isArray(media)) return false;
  return media.some((m) => m && typeof m === 'object' && /^audio\//i.test(String(m.mime_type || m.mimeType || '').trim()));
}

function cleanVoiceUtterance(raw) {
  let s = collapseWs(raw);
  if (s.length >= 2 && s.startsWith('"') && s.endsWith('"')) {
    s = s.slice(1, -1);
  }
  return collapseWs(s.replace(/\\"/g, '"'));
}

function extractVoiceUtterances(talkerBlock) {
  const lines = String(talkerBlock ?? '').split(/\r?\n/);
  const utterances = [];
  let currentRole = null;
  let currentParts = [];

  const flushUser = () => {
    if (currentRole !== 'user' || currentParts.length === 0) {
      currentParts = [];
      return;
    }
    const cleaned = cleanVoiceUtterance(currentParts.join(' '));
    currentParts = [];
    if (!cleaned) return;
    const prev = utterances.length > 0 ? utterances[utterances.length - 1] : '';
    if (prev && prev.toLowerCase() === cleaned.toLowerCase()) return;
    utterances.push(cleaned);
  };

  for (const rawLine of lines) {
    const trimmed = rawLine.trim();
    if (!trimmed) continue;
    const m = /^(?:\[[^\]]+\]\s*)?(user|talker)\s*:\s*(.*)$/i.exec(trimmed);
    if (m) {
      flushUser();
      currentRole = m[1].toLowerCase();
      if (currentRole === 'user') {
        currentParts = [m[2]];
      }
    } else if (currentRole === 'user') {
      currentParts.push(trimmed);
    }
  }
  flushUser();
  return utterances.join(' · ');
}

function extractUserTurnInfo(content, media = null) {
  const audioAttached = hasAudioMedia(media);
  if (content === null || content === undefined) {
    return { text: audioAttached ? '[Voice]' : '', is_voice: audioAttached };
  }
  const raw = typeof content === 'string' ? content : JSON.stringify(content);
  let body = raw;
  const openMatch = /<USER_REQUEST>/i.exec(raw);
  if (openMatch) {
    const bodyStart = openMatch.index + openMatch[0].length;
    const rest = raw.slice(bodyStart);
    const closeIdx = rest.search(/<\/USER_REQUEST>/i);
    if (closeIdx !== -1) {
      body = rest.slice(0, closeIdx);
    }
  }

  const trimmedBody = body.trim();
  let rem = trimmedBody;
  let hasVoiceInstructions = false;
  const leadingViMatch = /^<voice_instructions>[\s\S]*?<\/voice_instructions>\s*/i.exec(rem);
  if (leadingViMatch) {
    hasVoiceInstructions = true;
    rem = rem.slice(leadingViMatch[0].length).trim();
  }

  const closedTalkerMatch = /^<talker_agent_context>([\s\S]*?)<\/talker_agent_context>(?:\s*<ADDITIONAL_METADATA>[\s\S]*)?$/i.exec(rem);
  if (closedTalkerMatch) {
    const spoken = extractVoiceUtterances(closedTalkerMatch[1]);
    return { text: spoken || '[Voice]', is_voice: true };
  }

  const unclosedTalkerMatch = /^<talker_agent_context>\s*([\s\S]+)$/i.exec(rem);
  if (unclosedTalkerMatch && /^(?:\[[^\]]+\]\s*)?(?:user|talker)\s*:/im.test(unclosedTalkerMatch[1])) {
    const spoken = extractVoiceUtterances(unclosedTalkerMatch[1].replace(/<\/talker_agent_context>[\s\S]*$/i, ''));
    return { text: spoken || '[Voice]', is_voice: true };
  }

  if (hasVoiceInstructions) {
    const plainAfterVi = collapseWs(rem.replace(/<ADDITIONAL_METADATA>[\s\S]*$/i, ''));
    return { text: plainAfterVi || '[Voice]', is_voice: true };
  }

  const cleaned = collapseWs(body);
  let finalText = cleaned;
  if (!cleaned || /^@\[Quote\]$/i.test(cleaned)) {
    const quoted = extractQuoteFallback(raw);
    if (quoted) finalText = quoted;
  } else {
    finalText = collapseWs(cleaned.replace(/^@\[Quote\]\s*/i, '')) || cleaned;
  }

  if (audioAttached) {
    return { text: finalText || '[Voice]', is_voice: true };
  }
  return { text: finalText, is_voice: false };
}

const CUSTOM_SKILL_READ_TOOLS = new Set(['read_file', 'view_file']);
const EXCLUDED_ANTIGRAVITY_SYSTEM_ROOT_RE = /(?:^|\/)\.gemini\/(?:(?:config|antigravity)\/)?(?:builtin|plugins)\//i;
const GLOBAL_CUSTOM_SKILL_RE = /(?:^|\/)\.gemini\/(?:(?:config|antigravity)\/)?skills\/([^/]+)\/skill\.md$/i;
const WORKSPACE_CUSTOM_SKILL_RE = /(?:^|\/)(?:\.agents|\.agent|_agents|_agent|\.claude)\/skills\/([^/]+)\/skill\.md$/i;

export function detectCustomSkillCall(tc) {
  if (!tc || typeof tc !== 'object') return null;
  const rawName = tc.name || tc.tool_name || tc.function?.name;
  const toolName = String(rawName || '').trim().toLowerCase();
  if (!CUSTOM_SKILL_READ_TOOLS.has(toolName)) return null;

  let args = tc.args ?? tc.arguments ?? tc.function?.arguments;
  if (typeof args === 'string') {
    try {
      args = JSON.parse(args);
    } catch {
      return null;
    }
  }
  if (!args || typeof args !== 'object' || Array.isArray(args)) return null;

  const pathCandidates = [args.Path, args.path, args.AbsolutePath, args.file_path, args.TargetFile];
  const rawPath = pathCandidates.find((p) => typeof p === 'string' && p.trim().length > 0);
  if (!rawPath) return null;

  const normalized = unquoteArg(rawPath).trim().replace(/\\/g, '/').replace(/\/+/g, '/');
  if (!normalized || !/\/skill\.md$/i.test(normalized)) return null;

  if (EXCLUDED_ANTIGRAVITY_SYSTEM_ROOT_RE.test(normalized)) {
    return null;
  }

  let match = GLOBAL_CUSTOM_SKILL_RE.exec(normalized);
  let source = 'global';
  if (!match) {
    match = WORKSPACE_CUSTOM_SKILL_RE.exec(normalized);
    source = 'workspace';
  }
  if (!match) return null;

  const skillName = String(match[1] || '').trim();
  if (!skillName || skillName === '.' || skillName === '..') return null;

  return { name: skillName, source };
}

function extractToolDetails(toolCalls) {
  if (!Array.isArray(toolCalls)) return [];
  const out = [];
  for (const tc of toolCalls) {
    if (tc && typeof tc === 'object') {
      const name = tc.name || tc.tool_name || tc.function?.name;
      if (!name) continue;
      let args = tc.args ?? tc.arguments ?? tc.function?.arguments;
      if (typeof args === 'string') {
        try {
          args = JSON.parse(args);
        } catch {
          args = null;
        }
      }
      let summary = '';
      if (args && typeof args === 'object') {
        if (args.toolSummary) summary = unquoteArg(args.toolSummary);
        else if (args.focus) summary = unquoteArg(args.focus);
        else if (args.Role) {
          summary = `${unquoteArg(args.TypeName || '')}: ${unquoteArg(args.Role)}`.replace(/^:\s*/, '');
        } else if (args.Path) {
          const cleanPath = unquoteArg(args.Path).replace(/\\/g, '/');
          summary = basename(cleanPath) || cleanPath;
        } else if (args.ToolName) {
          summary = `${unquoteArg(args.ServerName || '')}.${unquoteArg(args.ToolName)}`.replace(/^\./, '');
        } else if (args.query) summary = unquoteArg(args.query);
        else if (args.CommandLine) summary = collapseWs(unquoteArg(args.CommandLine));
      }
      out.push({ name: String(name), summary: truncate(collapseWs(summary), 80) });
    } else if (typeof tc === 'string' && tc) {
      out.push({ name: tc, summary: '' });
    }
  }
  return out;
}

function computeCurrentContext(contextSteps, peakCtx) {
  const n = contextSteps.length;
  if (n === 0) return 0;
  if (n === 1) return contextSteps[0].input_tokens;
  const lastStep = contextSteps[n - 1];
  const lastIn = lastStep.input_tokens;
  const prevIn = contextSteps[n - 2].input_tokens;
  if (lastStep.after_compaction || lastIn < prevIn * 0.65) return lastIn;
  return Math.max(lastIn, prevIn) || peakCtx;
}

function analyzeOptimum(
  tokenSteps,
  peakCtx,
  overallCachePct,
  userTurns,
  contextWindow,
  effectiveWarn,
  effectiveCrit,
  compactionInfo = null,
) {
  const n = tokenSteps.length;
  const stepToks = n > 0 ? tokenSteps.map((s) => s.total_tokens) : [0];
  const contextSteps = tokenSteps.filter((s) => s.input_tokens > 0);
  const baseContext = contextSteps.length > 0 ? contextSteps[0].input_tokens : 0;
  const compactionPending = Boolean(compactionInfo?.pending);
  const w = n > 0 ? Math.max(3, Math.round(n / 4)) : 1;
  const totalStepToks = stepToks.reduce((a, b) => a + b, 0);
  const meanTokens = n > 0 ? totalStepToks / n : 0;
  const recentToks = stepToks.slice(-w);
  const marginalTokens = recentToks.reduce((a, b) => a + b, 0) / Math.max(1, recentToks.length);

  if (compactionPending) {
    const summaryTok = safeNonNegInt(compactionInfo?.summary_output_tokens);
    const preCompact = safeNonNegInt(compactionInfo?.pre_compact_context);
    const cCurr = Math.max(0, baseContext + summaryTok);
    const sessionGrowth = Math.max(0, cCurr - baseContext);
    const ctxPct = effectiveCrit > 0 ? cCurr / effectiveCrit : 0;
    const ctxWindowPct = contextWindow > 0 ? Math.round((cCurr / contextWindow) * 1000) / 10 : 0;
    const perfZone = computePerfZone(cCurr, effectiveWarn, effectiveCrit);
    const ctxFloor = Math.min(20_000, Math.floor(effectiveCrit * 0.2));
    const u = clamp((cCurr - ctxFloor) / Math.max(1, effectiveCrit - ctxFloor), 0, 1.2);
    const pCtx = clamp(u ** 1.7, 0, 1);
    const pCtxFloor = cCurr >= effectiveCrit ? 0.82 : 0.72 * pCtx;
    const score = Math.max(0, Math.round(100 * (1 - clamp(pCtxFloor, 0, 1))));

    let state = 'new';
    let label = 'Nên tạo mới';
    if (score >= 55) {
      state = 'ok';
      label = 'Đã /compact';
    } else if (score >= 25) {
      state = 'near';
      label = 'Sắp tới hạn';
    }

    let perfAdvice;
    if (perfZone === 'red') {
      perfAdvice = `Đã /compact nhưng ngữ cảnh tạm tính vẫn quá tải (~${fmtNum(cCurr)}) — nên lưu Handoff và mở phiên chat mới để tránh suy giảm chất lượng.`;
    } else if (perfZone === 'yellow') {
      perfAdvice = `Đã /compact nhưng ngữ cảnh tạm tính vẫn ở mức cao (~${fmtNum(cCurr)}) — theo dõi độ phình hoặc lưu Handoff trước khi nghỉ lâu (số thực khớp ở lượt kế).`;
    } else {
      perfAdvice =
        cCurr > 0
          ? `Đã /compact xong — ngữ cảnh tạm tính còn ~${fmtNum(cCurr)} (chờ lượt kế để khớp số token thực từ model).`
          : 'Đã /compact xong — chờ lượt kế để đo chính xác ngữ cảnh từ model.';
    }
    const stepRef = Number.isInteger(compactionInfo?.step_index) ? ` ở bước #${compactionInfo.step_index}` : '';
    const fromTo = preCompact > 0 && cCurr > 0 ? ` (từ ${fmtNum(preCompact)} xuống tạm tính ~${fmtNum(cCurr)})` : '';
    const reason = `Vừa /compact${stepRef}${fromTo} — sẽ khớp số token thực ngay ở lượt kế tiếp.`;

    return {
      state,
      label,
      score,
      compaction_pending: true,
      perf_zone: perfZone,
      perf_advice: perfAdvice,
      base_context: baseContext,
      current_context: cCurr,
      session_growth: sessionGrowth,
      context_window: contextWindow,
      ctx_window_pct: ctxWindowPct,
      ctx_pct: Math.round(ctxPct * 1000) / 10,
      marginal_tokens: Math.round(marginalTokens),
      mean_tokens: Math.round(meanTokens),
      recent_cache_pct: Math.round(overallCachePct * 10) / 10,
      delta_uncached: 0,
      reason,
    };
  }

  const cCurr = computeCurrentContext(contextSteps, peakCtx);
  const sessionGrowth = Math.max(0, cCurr - baseContext);

  const ctxPct = effectiveCrit > 0 ? cCurr / effectiveCrit : 0;
  const ctxWindowPct = contextWindow > 0 ? Math.round((cCurr / contextWindow) * 1000) / 10 : 0;
  const perfZone = computePerfZone(cCurr, effectiveWarn, effectiveCrit);
  const perfAdvice = getPerfAdvice(perfZone);

  const earlyThreshold = Math.min(50_000, effectiveWarn);
  if ((n < 4 && cCurr < effectiveWarn) || (n < 6 && cCurr < earlyThreshold)) {
    const turnTxt = userTurns > 0 ? ` (${userTurns} lượt hỏi)` : '';
    return {
      state: 'wait',
      label: 'Mới bắt đầu',
      score: 100,
      compaction_pending: false,
      perf_zone: perfZone,
      perf_advice: perfAdvice,
      base_context: baseContext,
      current_context: cCurr,
      session_growth: sessionGrowth,
      context_window: contextWindow,
      ctx_window_pct: ctxWindowPct,
      ctx_pct: Math.round(ctxPct * 1000) / 10,
      marginal_tokens: Math.round(marginalTokens),
      mean_tokens: Math.round(meanTokens),
      recent_cache_pct: Math.round(overallCachePct * 10) / 10,
      delta_uncached: 0,
      reason: `Mới ${n} bước${turnTxt}, ngữ cảnh ${fmtNum(cCurr)}/${fmtNum(contextWindow)} (${ctxWindowPct.toFixed(0)}%) — cứ tiếp tục thoải mái.`,
    };
  }

  const wSer = Math.min(n, Math.max(3, Math.round(n / 4)));
  const startIdx = Math.max(n > 1 ? 1 : 0, n - wSer);
  const recent = tokenSteps.slice(startIdx);
  const sumIn = recent.reduce((a, s) => a + s.input_tokens, 0);
  const sumCached = recent.reduce((a, s) => a + s.cached_tokens, 0);
  const sumUncached = recent.reduce((a, s) => a + s.uncached_input_tokens, 0);
  const rCache = sumIn > 0 ? clamp(sumCached / sumIn, 0, 1) : clamp(overallCachePct / 100, 0, 1);
  const deltaU = sumUncached / Math.max(1, recent.length);
  const recentCachePct = rCache * 100;

  const ctxFloor = Math.min(20_000, Math.floor(effectiveCrit * 0.2));
  const u = clamp((cCurr - ctxFloor) / Math.max(1, effectiveCrit - ctxFloor), 0, 1.2);
  const pCtx = clamp(u ** 1.7, 0, 1);
  const pMiss = clamp((0.92 - rCache) / 0.52, 0, 1);
  const pCreep = clamp((deltaU - 4_000) / 36_000, 0, 1);
  const sCtx = cCurr <= 25_000 ? 0 : clamp(cCurr / 50_000, 0.2, 1);
  const pEcon = sCtx * (0.55 * pMiss + 0.45 * pCreep);
  const pDepth = clamp((n - 30) / 120, 0, 1);

  const ratio = meanTokens > 0 ? marginalTokens / meanTokens : 1;
  const burnToks = n > 0 ? tokenSteps.map((s) => s.uncached_input_tokens + s.output_tokens) : [0];
  const burnMean = n > 0 ? burnToks.reduce((a, b) => a + b, 0) / n : 0;
  const burnRecent = burnToks.slice(-w);
  const burnMarginal = burnRecent.reduce((a, b) => a + b, 0) / Math.max(1, burnRecent.length);
  const burnRatio = burnMean > 0 ? burnMarginal / burnMean : 1;
  const pBurn = sCtx * clamp((burnRatio - 1.3) / 1.2, 0, 1);

  let resetStep = 0;
  let resetLabel = '';
  let pReset = 0;
  const lastThree = tokenSteps.slice(-3).reverse();
  const weights = [1.0, 0.7, 0.4];
  for (let age = 0; age < lastThree.length; age++) {
    const s = lastThree[age];
    if (s.cache_miss) {
      pReset = weights[age];
      resetStep = s.step_index ?? 0;
      resetLabel = s.cache_miss_label || '';
      break;
    }
  }
  pReset *= sCtx;

  const wTotal = 0.38 * pCtx + 0.22 * pEcon + 0.15 * pBurn + 0.12 * pReset + 0.13 * pDepth;
  const pCtxFloor = cCurr >= effectiveCrit ? 0.82 : 0.72 * pCtx;
  const pTotal = Math.max(wTotal, pCtxFloor);
  const score = Math.max(0, Math.round(100 * (1 - clamp(pTotal, 0, 1))));

  let state = 'new';
  let label = 'Nên tạo mới';
  if (score >= 55) {
    state = 'ok';
    label = 'Tiếp tục';
  } else if (score >= 25) {
    state = 'near';
    label = 'Sắp tới hạn';
  }

  const why = [];
  const zoneLbl = getPerfZoneLabel(perfZone);
  if (cCurr >= effectiveCrit) {
    why.push(`Ngữ cảnh ${fmtNum(cCurr)}/${fmtNum(contextWindow)} (${ctxWindowPct.toFixed(0)}%, ${zoneLbl} ≥ ${fmtNum(effectiveCrit)})`);
  } else if (cCurr >= effectiveWarn) {
    why.push(`Ngữ cảnh ${fmtNum(cCurr)}/${fmtNum(contextWindow)} (${ctxWindowPct.toFixed(0)}%, ${zoneLbl} ≥ ${fmtNum(effectiveWarn)})`);
  } else {
    why.push(`Ngữ cảnh ${fmtNum(cCurr)}/${fmtNum(contextWindow)} (${ctxWindowPct.toFixed(0)}%, ${zoneLbl})`);
  }

  if (deltaU >= 25_000 || (cCurr > 40_000 && recentCachePct < 65)) {
    why.push(`cache gần đây thấp (${recentCachePct.toFixed(0)}%, nạp mới ~${fmtNum(deltaU)} tok/bước)`);
  } else if (recentCachePct >= 90 && deltaU <= 6_000) {
    why.push(`cache rất tốt (${recentCachePct.toFixed(0)}%, chỉ +${fmtNum(deltaU)} tok mới/bước)`);
  } else {
    why.push(`cache gần đây ${recentCachePct.toFixed(0)}% (+${fmtNum(deltaU)} tok mới/bước)`);
  }

  if (pReset > 0) {
    why.push(resetLabel ? `vừa mất cache ở bước #${resetStep} (${resetLabel})` : `vừa mất cache ở bước #${resetStep}`);
  }
  why.push(`biên ${fmtNum(marginalTokens)} tok/bước vs TB ${fmtNum(meanTokens)} tok/bước (x${ratio.toFixed(1)})`);

  return {
    state,
    label,
    score,
    compaction_pending: false,
    perf_zone: perfZone,
    perf_advice: perfAdvice,
    base_context: baseContext,
    current_context: cCurr,
    session_growth: sessionGrowth,
    context_window: contextWindow,
    ctx_window_pct: ctxWindowPct,
    ctx_pct: Math.round(ctxPct * 1000) / 10,
    marginal_tokens: Math.round(marginalTokens),
    mean_tokens: Math.round(meanTokens),
    recent_cache_pct: Math.round(recentCachePct * 10) / 10,
    delta_uncached: Math.round(deltaU),
    reason: `${why.join('; ')}.`,
  };
}

function analyzeTokenTrend(tokenSteps) {
  const toks = tokenSteps.map((s) => Number(s.total_tokens) || 0);
  const n = toks.length;
  if (n === 0) {
    return {
      min_tokens: 0,
      max_tokens: 0,
      range_tokens: 0,
      mean_tokens: 0,
      std_tokens: 0,
      cv_pct: 0,
      volatility_label: 'Chưa có dữ liệu',
      slope_per_step: 0,
      slope_per_10: 0,
      first_half_avg: 0,
      second_half_avg: 0,
      half_change_pct: 0,
      trend_state: 'flat',
      trend_label: 'Chưa đủ bước',
      summary: 'Chưa có bước gọi model nào.',
    };
  }

  const minT = Math.min(...toks);
  const maxT = Math.max(...toks);
  const rangeT = maxT - minT;
  const meanT = toks.reduce((a, b) => a + b, 0) / n;
  const varT = toks.reduce((a, c) => a + (c - meanT) ** 2, 0) / n;
  const stdT = Math.sqrt(varT);
  const cvPct = meanT > 1e-6 ? Math.round((stdT / meanT) * 1000) / 10 : 0;

  let volLabel = 'Dao động mạnh';
  if (n < 3) volLabel = 'Chưa đủ bước';
  else if (cvPct < 35) volLabel = 'Ổn định';
  else if (cvPct < 75) volLabel = 'Dao động vừa';

  let slope = 0;
  if (n >= 2) {
    const xMean = (n - 1) / 2;
    let num = 0;
    let den = 0;
    for (let i = 0; i < n; i++) {
      num += (i - xMean) * (toks[i] - meanT);
      den += (i - xMean) ** 2;
    }
    slope = den > 0 ? num / den : 0;
  }

  const mid = Math.max(1, Math.floor(n / 2));
  const firstSlice = toks.slice(0, mid);
  const secondSlice = toks.slice(mid);
  const firstAvg = firstSlice.reduce((a, b) => a + b, 0) / firstSlice.length;
  const secondAvg = (secondSlice.length ? secondSlice : toks).reduce((a, b) => a + b, 0) / (secondSlice.length || n);
  const halfChangePct = firstAvg > 1e-6 ? Math.round(((secondAvg - firstAvg) / firstAvg) * 1000) / 10 : 0;

  let trendState = 'flat';
  let trendLabel = 'Đi ngang';
  if (n < 4) {
    trendLabel = 'Chưa đủ bước';
  } else if (halfChangePct >= 25 && slope > 0) {
    trendState = 'up_fast';
    trendLabel = 'Tăng nhanh';
  } else if (halfChangePct >= 10 && slope > 0) {
    trendState = 'up';
    trendLabel = 'Tăng nhẹ';
  } else if (halfChangePct <= -15 && slope < 0) {
    trendState = 'down';
    trendLabel = 'Đang giảm';
  }

  const sign = slope >= 0 ? '+' : '-';
  const pctSign = halfChangePct >= 0 ? '+' : '';
  const summary =
    `Nửa sau so với nửa đầu ${pctSign}${halfChangePct.toFixed(0)}% ` +
    `(tốc độ ${sign}${fmtNum(Math.abs(slope))} tok/bước); ` +
    `${volLabel.toLowerCase()} (${fmtNum(minT)}–${fmtNum(maxT)} tok).`;

  return {
    min_tokens: minT,
    max_tokens: maxT,
    range_tokens: rangeT,
    mean_tokens: Math.round(meanT),
    std_tokens: Math.round(stdT),
    cv_pct: cvPct,
    volatility_label: volLabel,
    slope_per_step: Math.round(slope),
    slope_per_10: Math.round(slope * 10),
    first_half_avg: Math.round(firstAvg),
    second_half_avg: Math.round(secondAvg),
    half_change_pct: halfChangePct,
    trend_state: trendState,
    trend_label: trendLabel,
    summary,
  };
}

function hasExitPlanModeCall(toolCalls) {
  if (!Array.isArray(toolCalls)) return false;
  for (const tc of toolCalls) {
    if (tc && typeof tc === 'object') {
      const rawName = tc.name || tc.tool_name || tc.function?.name;
      if (String(rawName || '').trim().toLowerCase() === 'exit_plan_mode') return true;
    } else if (typeof tc === 'string' && tc.trim().toLowerCase() === 'exit_plan_mode') {
      return true;
    }
  }
  return false;
}

function isPlanReviewStep(step) {
  if (!step || typeof step !== 'object') return false;
  if (typeof step.content !== 'string') return false;
  const src = String(step.source || '').trim().toUpperCase();
  const typ = String(step.type || '').trim().toUpperCase();
  if (src === 'USER_EXPLICIT' || src === 'MODEL') return false;
  if (typ === 'PLANNER_RESPONSE' || typ === 'CHECKPOINT' || typ === 'GENERIC') return false;
  if (typ !== 'USER_INPUT' && typ !== 'SYSTEM_MESSAGE' && src !== 'SYSTEM') return false;
  if (/<USER_REQUEST>/i.test(step.content)) return false;
  return /^\[plan review\]/i.test(step.content.trim());
}

function parseToolArgs(tc) {
  let args = tc?.args ?? tc?.arguments ?? tc?.function?.arguments;
  if (typeof args === 'string') {
    try {
      args = JSON.parse(args);
    } catch {
      return null;
    }
  }
  return args && typeof args === 'object' && !Array.isArray(args) ? args : null;
}

function extractSubagentToolCalls(toolCalls, stepIdx, tsSec) {
  if (!Array.isArray(toolCalls) || toolCalls.length === 0) return [];
  const out = [];
  for (const tc of toolCalls) {
    if (!tc || typeof tc !== 'object') continue;
    const rawName = String(tc.name || tc.tool_name || tc.function?.name || '').trim().toLowerCase();
    const args = parseToolArgs(tc);
    if (!args) continue;

    if (rawName === 'invoke_subagent') {
      const role = collapseWs(unquoteArg(args.Role || args.role || ''));
      const typeName = collapseWs(unquoteArg(args.TypeName || args.type_name || args.typeName || ''));
      const requestedModel = collapseWs(unquoteArg(args.Model || args.model || ''));
      const workspace = collapseWs(unquoteArg(args.Workspace || args.workspace || ''));
      out.push({
        conversation_id: '',
        role: truncate(role || typeName || 'Subagent', 80),
        type_name: truncate(typeName || 'subagent', 40),
        requested_model: truncate(requestedModel, 60),
        workspace: truncate(workspace, 32),
        step_index: stepIdx,
        timestamp: tsSec,
      });
    } else if (rawName === 'swarm') {
      const action = String(unquoteArg(args.action || '')).trim().toLowerCase();
      if (action !== 'add') continue;
      const name = collapseWs(unquoteArg(args.name || ''));
      const requestedModel = collapseWs(unquoteArg(args.model || ''));
      const workspace = collapseWs(unquoteArg(args.workspace || ''));
      out.push({
        conversation_id: '',
        role: truncate(name || 'swarm-worker', 80),
        type_name: 'swarm',
        requested_model: truncate(requestedModel, 60),
        workspace: truncate(workspace, 32),
        step_index: stepIdx,
        timestamp: tsSec,
      });
    }
  }
  return out;
}

function extractConversationIdsFromContent(content) {
  if (content === null || content === undefined) return [];
  const raw = typeof content === 'string' ? content : JSON.stringify(content);
  const found = [];
  const seen = new Set();
  SUBAGENT_CID_RE.lastIndex = 0;
  let m;
  while ((m = SUBAGENT_CID_RE.exec(raw)) !== null) {
    const id = String(m[1] || '').trim();
    const key = id.toLowerCase();
    if (isValidConversationId(id) && !seen.has(key)) {
      seen.add(key);
      found.push(id);
    }
  }
  return found;
}

function flushPendingSubagents(pendingBatch, pendingIds, targetList) {
  if (!pendingBatch || pendingBatch.length === 0) return;
  const uniqueIds = [];
  const seen = new Set();
  for (const id of pendingIds || []) {
    const key = id.toLowerCase();
    if (!seen.has(key)) {
      seen.add(key);
      uniqueIds.push(id);
    }
  }
  if (pendingBatch.length === uniqueIds.length && uniqueIds.length > 0) {
    for (let i = 0; i < pendingBatch.length; i++) {
      pendingBatch[i].conversation_id = uniqueIds[i];
    }
  }
  for (const inv of pendingBatch) {
    targetList.push(inv);
  }
  pendingBatch.length = 0;
  if (pendingIds) pendingIds.length = 0;
}

function createRoleAccumulator(role) {
  return {
    role,
    lastModel: '',
    models: new Set(),
    steps: 0,
    meteredSteps: 0,
    unmeteredSteps: 0,
    toolCalls: 0,
    currentContext: 0,
    peakContext: 0,
    inputTokens: 0,
    uncachedInputTokens: 0,
    cachedTokens: 0,
    outputTokens: 0,
    totalTokens: 0,
  };
}

function finalizeRoleSummary(acc, totalBurnTokens, totalAllTokens, fallbackModel, contextWindows) {
  const burnTokens = acc.uncachedInputTokens + acc.outputTokens;
  const cacheHitPct = acc.inputTokens > 0 ? Math.round((acc.cachedTokens / acc.inputTokens) * 1000) / 10 : 0;
  const burnSharePct = totalBurnTokens > 0 ? Math.round((burnTokens / totalBurnTokens) * 1000) / 10 : 0;
  const tokenSharePct = totalAllTokens > 0 ? Math.round((acc.totalTokens / totalAllTokens) * 1000) / 10 : 0;
  const resolvedModel = acc.lastModel || fallbackModel || 'unknown';
  return {
    role: acc.role,
    model: resolvedModel,
    models: Array.from(acc.models),
    context_window: resolveContextWindow(resolvedModel, contextWindows),
    steps: acc.steps,
    metered_steps: acc.meteredSteps,
    unmetered_steps: acc.unmeteredSteps,
    tool_calls: acc.toolCalls,
    current_context: acc.currentContext,
    peak_context: acc.peakContext,
    input_tokens: acc.inputTokens,
    uncached_input_tokens: acc.uncachedInputTokens,
    cached_tokens: acc.cachedTokens,
    output_tokens: acc.outputTokens,
    total_tokens: acc.totalTokens,
    burn_tokens: burnTokens,
    cache_hit_pct: cacheHitPct,
    burn_share_pct: burnSharePct,
    token_share_pct: tokenSharePct,
  };
}

function computeContextRunway(
  tokenSteps,
  currentContext,
  perfWarn,
  perfCrit,
  compactionPending,
  lastCompactionStepIdx,
  firstMeteredStepIdx,
) {
  const tokensToWarn = Math.max(0, perfWarn - currentContext);
  const tokensToCrit = Math.max(0, perfCrit - currentContext);
  if (compactionPending) {
    return {
      status: 'insufficient',
      avg_growth_per_turn: 0,
      sample_turns: 0,
      tokens_to_warn: tokensToWarn,
      tokens_to_crit: tokensToCrit,
      turns_to_warn: null,
      turns_to_crit: null,
    };
  }

  const byTurn = new Map();
  const turnOrder = [];
  for (const s of tokenSteps) {
    if (!s.has_usage || s.input_tokens <= 0) continue;
    if (s.step_index <= lastCompactionStepIdx) continue;
    if (s.step_index === firstMeteredStepIdx) continue;
    if (s.after_compaction) continue;
    if (!Number.isInteger(s.turn_index) || s.turn_index <= 0) continue;
    if (!byTurn.has(s.turn_index)) {
      byTurn.set(s.turn_index, 0);
      turnOrder.push(s.turn_index);
    }
    byTurn.set(s.turn_index, byTurn.get(s.turn_index) + (Number(s.delta_context) || 0));
  }

  const turnDeltas = turnOrder.map((ti) => byTurn.get(ti));
  const recent = turnDeltas.slice(-3);
  if (recent.length === 0) {
    return {
      status: 'insufficient',
      avg_growth_per_turn: 0,
      sample_turns: 0,
      tokens_to_warn: tokensToWarn,
      tokens_to_crit: tokensToCrit,
      turns_to_warn: null,
      turns_to_crit: null,
    };
  }

  const avg = Math.round(recent.reduce((a, b) => a + b, 0) / recent.length);
  if (avg <= 0) {
    return {
      status: 'stable',
      avg_growth_per_turn: avg,
      sample_turns: recent.length,
      tokens_to_warn: tokensToWarn,
      tokens_to_crit: tokensToCrit,
      turns_to_warn: null,
      turns_to_crit: null,
    };
  }

  const turnsToWarn = currentContext >= perfWarn ? 0 : Math.ceil((perfWarn - currentContext) / avg);
  const turnsToCrit = currentContext >= perfCrit ? 0 : Math.ceil((perfCrit - currentContext) / avg);
  const status = currentContext >= perfCrit ? 'overloaded' : currentContext >= perfWarn ? 'warn_reached' : 'projected';
  return {
    status,
    avg_growth_per_turn: avg,
    sample_turns: recent.length,
    tokens_to_warn: tokensToWarn,
    tokens_to_crit: tokensToCrit,
    turns_to_warn: turnsToWarn,
    turns_to_crit: turnsToCrit,
  };
}

export function analyzeTranscriptText(rawText, sessionId, config = DEFAULT_CONFIG) {
  const cfg = normalizeConfig(config);
  const lines = String(rawText ?? '').split(/\r?\n/);

  const parsedSteps = [];
  for (let lineNo = 0; lineNo < lines.length; lineNo++) {
    const rawLine = lines[lineNo].trim();
    if (!rawLine) continue;
    let step;
    try {
      step = JSON.parse(rawLine);
    } catch {
      continue;
    }
    if (!step || typeof step !== 'object' || Array.isArray(step)) continue;
    parsedSteps.push({ step, lineNo });
  }

  let firstExitPlanPos = -1;
  let firstPlanReviewPos = -1;
  for (let i = 0; i < parsedSteps.length; i++) {
    const s = parsedSteps[i].step;
    if (firstExitPlanPos === -1 && hasExitPlanModeCall(s.tool_calls)) firstExitPlanPos = i;
    if (firstPlanReviewPos === -1 && isPlanReviewStep(s)) firstPlanReviewPos = i;
  }
  const orchestratorDetected = firstExitPlanPos !== -1 || firstPlanReviewPos !== -1;
  let currentPhase =
    firstPlanReviewPos !== -1 && (firstExitPlanPos === -1 || firstPlanReviewPos < firstExitPlanPos)
      ? 'executor'
      : 'planner';

  let title = '';
  let lastPrompt = '';
  let userTurnCount = 0;
  let toolCallCount = 0;
  let errorCount = 0;
  let firstTs = 0;
  let lastTs = 0;
  let lastTokenTs = 0;
  let lastModel = '';
  let prevMs = null;
  let prevCtx = 0;

  let totalUncachedIn = 0;
  let totalCachedIn = 0;
  let totalOut = 0;
  let peakCtx = 0;
  let cumTokens = 0;
  let prevContextStep = null;
  let modelSwitchCount = 0;
  let tokensReloadedByMiss = 0;
  let compactionCount = 0;
  let compactionPending = false;
  let lastCompaction = null;
  let firstBaseContext = 0;
  let firstMeteredStepIdx = -1;
  let lastCompletedCompactionStepIdx = -1;
  let lastModelPhase = '';
  let handoffCount = 0;

  const lastModelByRole = { planner: '', executor: '' };
  const prevContextStepByRole = { planner: null, executor: null };
  const roleAcc = {
    planner: createRoleAccumulator('planner'),
    executor: createRoleAccumulator('executor'),
  };
  const compactions = [];
  const subagentInvocations = [];
  const pendingSubagentBatch = [];
  const pendingSubagentIds = [];

  const modelsMap = new Map();
  const toolsMap = new Map();
  const skillsMap = new Map();
  const turnsMap = new Map();
  const steps = [];
  const tokenSteps = [];
  const modelSteps = [];
  const cacheMissEvents = [];

  for (let i = 0; i < parsedSteps.length; i++) {
    const { step, lineNo } = parsedSteps[i];

    const stepIdx = Number.isInteger(step.step_index) ? step.step_index : lineNo;
    const stepType = String(step.type || '');
    const statusStr = String(step.status || 'DONE').toUpperCase();
    const errRaw = step.error;
    const errText =
      typeof errRaw === 'string'
        ? errRaw
        : errRaw && typeof errRaw === 'object' && Object.keys(errRaw).length > 0
          ? JSON.stringify(errRaw)
          : '';

    if (statusStr === 'ERROR' || errText) errorCount += 1;

    const stepMs = parseIsoMs(step.created_at);
    const tsSec = stepMs !== null ? Math.floor(stepMs / 1000) : 0;
    if (tsSec > 0) {
      if (firstTs === 0 || tsSec < firstTs) firstTs = tsSec;
      if (tsSec > lastTs) lastTs = tsSec;
    }

    let durationMs = 0;
    if (stepMs !== null && prevMs !== null) {
      const diff = Math.trunc(stepMs - prevMs);
      if (diff > 0 && diff <= 600_000) durationMs = diff;
    }
    if (stepMs !== null) prevMs = stepMs;

    if (isPlanReviewStep(step)) {
      currentPhase = 'planner';
      steps.push({
        step_index: stepIdx,
        turn_index: userTurnCount,
        timestamp: tsSec,
        type: stepType,
        status: statusStr,
        model: lastModelByRole.planner || lastModel || 'unknown',
        role: 'planner',
        orchestrator_handoff: false,
        handoff_from_role: '',
        has_usage: false,
        input_tokens: 0,
        uncached_input_tokens: 0,
        cached_tokens: 0,
        output_tokens: 0,
        total_tokens: 0,
        delta_context: 0,
        cache_hit_rate: 0,
        duration_ms: durationMs,
        idle_gap_seconds: 0,
        model_switched: false,
        prev_model: '',
        cache_miss: false,
        cache_miss_cause: '',
        cache_miss_label: '',
        cum_tokens: cumTokens,
        tool_details: [],
        preview: '[plan review]',
        error: errText ? truncate(errText, 240) : '',
      });
      continue;
    }

    if (stepType === 'USER_INPUT' || stepType === 'PLANNER_RESPONSE') {
      flushPendingSubagents(pendingSubagentBatch, pendingSubagentIds, subagentInvocations);
    } else if (stepType === 'GENERIC' && pendingSubagentBatch.length > 0) {
      const ids = extractConversationIdsFromContent(step.content);
      for (const id of ids) {
        pendingSubagentIds.push(id);
      }
    }

    if (stepType === 'USER_INPUT' && orchestratorDetected && currentPhase === 'executor') {
      currentPhase = 'planner';
    }

    const isCheckpoint = stepType.toUpperCase() === 'CHECKPOINT';
    const rawModel = String(step.model || '').trim();
    if (rawModel && !isCheckpoint) {
      lastModel = rawModel;
      if (orchestratorDetected) lastModelByRole[currentPhase] = rawModel;
    }
    const modelUsed =
      (!isCheckpoint && rawModel) ||
      (orchestratorDetected ? lastModelByRole[currentPhase] || 'unknown' : lastModel || 'unknown');

    const toolDetails = extractToolDetails(step.tool_calls);
    if (toolDetails.length > 0) {
      toolCallCount += toolDetails.length;
      for (const td of toolDetails) {
        toolsMap.set(td.name, (toolsMap.get(td.name) || 0) + 1);
      }
    }
    if (stepType === 'PLANNER_RESPONSE' && Array.isArray(step.tool_calls) && step.tool_calls.length > 0) {
      const invs = extractSubagentToolCalls(step.tool_calls, stepIdx, tsSec);
      for (const inv of invs) {
        pendingSubagentBatch.push(inv);
      }
    }

    let preview = '';
    if (stepType === 'USER_INPUT') {
      userTurnCount += 1;
      const turnInfo = extractUserTurnInfo(step.content, step.media);
      const promptText = turnInfo.text;
      if (promptText) {
        if (!title) title = truncate(promptText, 120);
        lastPrompt = promptText;
      }
      turnsMap.set(userTurnCount, {
        turn_index: userTurnCount,
        step_index: stepIdx,
        timestamp: tsSec,
        text: truncate(promptText, 200),
        is_voice: turnInfo.is_voice,
        step_count: 0,
        input_tokens: 0,
        uncached_input_tokens: 0,
        cached_tokens: 0,
        output_tokens: 0,
        total_tokens: 0,
        tool_calls: 0,
      });
      preview = truncate(promptText, 160);
    } else if (step.content !== null && step.content !== undefined) {
      const rawPreview = typeof step.content === 'string' ? step.content : JSON.stringify(step.content);
      preview = truncate(collapseWs(rawPreview), 160);
    }

    const stepFailedForSkill = statusStr === 'ERROR' || statusStr === 'CANCELED' || Boolean(errText);
    if (stepType !== 'USER_INPUT' && !stepFailedForSkill && Array.isArray(step.tool_calls) && step.tool_calls.length > 0) {
      for (const tc of step.tool_calls) {
        const detected = detectCustomSkillCall(tc);
        if (!detected) continue;
        const skillKey = `${detected.source}:${detected.name.toLowerCase()}`;
        let entry = skillsMap.get(skillKey);
        if (!entry) {
          entry = {
            name: detected.name,
            source: detected.source,
            count: 0,
            first_step_index: stepIdx,
            last_step_index: stepIdx,
            first_timestamp: tsSec,
            last_timestamp: tsSec,
            _turnsSet: new Set(),
          };
          skillsMap.set(skillKey, entry);
        }
        entry.count += 1;
        if (stepIdx < entry.first_step_index) entry.first_step_index = stepIdx;
        if (stepIdx > entry.last_step_index) entry.last_step_index = stepIdx;
        if (tsSec > 0) {
          if (entry.first_timestamp === 0 || tsSec < entry.first_timestamp) entry.first_timestamp = tsSec;
          if (tsSec > entry.last_timestamp) entry.last_timestamp = tsSec;
        }
        if (userTurnCount > 0) {
          entry._turnsSet.add(userTurnCount);
        }
      }
    }

    const uncachedIn = safeNonNegInt(step.input_tokens);
    const cachedIn = safeNonNegInt(step.cache_read_tokens);
    const outTok = safeNonNegInt(step.output_tokens);
    const totalIn = uncachedIn + cachedIn;
    const totalTok = totalIn + outTok;

    if (isCheckpoint) {
      const isCompletedCheckpoint = statusStr === 'DONE' && !errText;
      if (isCompletedCheckpoint) {
        compactionCount += 1;
        compactionPending = true;
        const preCompactCtx = prevCtx > 0 ? prevCtx : totalIn;
        lastCompaction = {
          step_index: stepIdx,
          timestamp: tsSec,
          pre_compact_context: preCompactCtx,
          summary_output_tokens: outTok,
        };
        if (compactions.length > 0 && compactions[compactions.length - 1].pending) {
          compactions[compactions.length - 1].pending = false;
        }
        compactions.push({
          index: compactions.length + 1,
          step_index: stepIdx,
          timestamp: tsSec,
          pre_context: preCompactCtx,
          post_context: null,
          estimated_post_context: Math.max(0, firstBaseContext + outTok),
          summary_output_tokens: outTok,
          saved_tokens: null,
          saved_pct: null,
          pending: true,
        });
        lastCompletedCompactionStepIdx = stepIdx;
        if (tsSec > lastTokenTs) lastTokenTs = tsSec;
      }
      steps.push({
        step_index: stepIdx,
        turn_index: userTurnCount,
        timestamp: tsSec,
        type: stepType,
        status: statusStr,
        model: modelUsed,
        role: orchestratorDetected ? currentPhase : '',
        orchestrator_handoff: false,
        handoff_from_role: '',
        has_usage: false,
        input_tokens: 0,
        uncached_input_tokens: 0,
        cached_tokens: 0,
        output_tokens: outTok,
        total_tokens: 0,
        delta_context: 0,
        cache_hit_rate: 0,
        duration_ms: durationMs,
        idle_gap_seconds: 0,
        model_switched: false,
        prev_model: '',
        cache_miss: false,
        cache_miss_cause: '',
        cache_miss_label: '',
        cum_tokens: cumTokens,
        tool_details: toolDetails,
        preview,
        error: errText ? truncate(errText, 240) : '',
      });
      continue;
    }

    let deltaCtx = 0;
    let justCompacted = false;
    if (totalIn > 0) {
      if (firstBaseContext === 0) {
        firstBaseContext = totalIn;
        firstMeteredStepIdx = stepIdx;
      }
      justCompacted = compactionPending;
      compactionPending = false;
      if (justCompacted && compactions.length > 0) {
        const latest = compactions[compactions.length - 1];
        latest.post_context = totalIn;
        latest.pending = false;
        latest.saved_tokens = Math.max(0, latest.pre_context - totalIn);
        latest.saved_pct = latest.pre_context > 0 ? Math.round((latest.saved_tokens / latest.pre_context) * 1000) / 10 : 0;
      }
      deltaCtx = prevCtx > 0 ? totalIn - prevCtx : totalIn;
      prevCtx = totalIn;
      if (totalIn > peakCtx) peakCtx = totalIn;
    }

    cumTokens += totalTok;

    if (totalTok > 0) {
      if (tsSec > lastTokenTs) lastTokenTs = tsSec;
      totalUncachedIn += uncachedIn;
      totalCachedIn += cachedIn;
      totalOut += outTok;
    }

    const isModelStep = totalTok > 0 || stepType === 'PLANNER_RESPONSE';
    const stepRole = orchestratorDetected ? currentPhase : '';
    let isPhaseHandoff = false;
    let handoffFromRole = '';
    if (isModelStep) {
      let m = modelsMap.get(modelUsed);
      if (!m) {
        m = {
          model: modelUsed,
          context_window: resolveContextWindow(modelUsed, cfg.contextWindows),
          steps: 0,
          input_tokens: 0,
          uncached_input_tokens: 0,
          cached_tokens: 0,
          output_tokens: 0,
          total_tokens: 0,
          unmetered_steps: 0,
        };
        modelsMap.set(modelUsed, m);
      }
      m.steps += 1;
      if (totalTok > 0) {
        m.input_tokens += totalIn;
        m.uncached_input_tokens += uncachedIn;
        m.cached_tokens += cachedIn;
        m.output_tokens += outTok;
        m.total_tokens += totalTok;
      } else {
        m.unmetered_steps += 1;
      }

      if (orchestratorDetected) {
        if (lastModelPhase && lastModelPhase !== stepRole) {
          isPhaseHandoff = true;
          handoffFromRole = lastModelPhase;
          handoffCount += 1;
        }
        const acc = roleAcc[stepRole];
        acc.steps += 1;
        acc.toolCalls += toolDetails.length;
        if (modelUsed && modelUsed !== 'unknown') {
          acc.lastModel = modelUsed;
          acc.models.add(modelUsed);
        }
        if (totalTok > 0) {
          acc.meteredSteps += 1;
          acc.inputTokens += totalIn;
          acc.uncachedInputTokens += uncachedIn;
          acc.cachedTokens += cachedIn;
          acc.outputTokens += outTok;
          acc.totalTokens += totalTok;
          if (totalIn > 0) {
            acc.currentContext = totalIn;
            if (totalIn > acc.peakContext) acc.peakContext = totalIn;
          }
        } else {
          acc.unmeteredSteps += 1;
        }
        lastModelPhase = stepRole;
      }

      const turn = turnsMap.get(userTurnCount);
      if (turn) {
        turn.step_count += 1;
        turn.tool_calls += toolDetails.length;
        if (totalTok > 0) {
          turn.input_tokens += totalIn;
          turn.uncached_input_tokens += uncachedIn;
          turn.cached_tokens += cachedIn;
          turn.output_tokens += outTok;
          turn.total_tokens += totalTok;
        }
      }
    }

    let idleGapSeconds = 0;
    let modelSwitched = false;
    let prevModelName = '';
    let cacheMiss = false;
    let cacheMissCause = '';
    let cacheMissLabel = '';

    if (totalIn > 0) {
      const refPrev = orchestratorDetected ? prevContextStepByRole[currentPhase] : prevContextStep;
      if (refPrev) {
        if (tsSec > 0 && refPrev.timestamp > 0 && tsSec > refPrev.timestamp) {
          idleGapSeconds = tsSec - refPrev.timestamp;
        }
        if (
          refPrev.model &&
          modelUsed &&
          refPrev.model !== 'unknown' &&
          modelUsed !== 'unknown' &&
          refPrev.model !== modelUsed
        ) {
          modelSwitched = true;
          prevModelName = refPrev.model;
          modelSwitchCount += 1;
        }
        if (totalIn > 30_000 && cachedIn < 0.2 * totalIn) {
          cacheMiss = true;
          if (modelSwitched) {
            cacheMissCause = 'model_switch';
            cacheMissLabel = `Đổi model (${prevModelName} → ${modelUsed})`;
          } else if (justCompacted || totalIn < refPrev.input_tokens * 0.65) {
            cacheMissCause = 'context_reset';
            cacheMissLabel = 'Sau /compact hoặc cắt ngữ cảnh';
          } else if (idleGapSeconds >= 300) {
            cacheMissCause = 'idle_timeout';
            cacheMissLabel = `Nghỉ ${fmtIdleDuration(idleGapSeconds)} (hết TTL)`;
          } else {
            cacheMissCause = 'prefix_changed';
            cacheMissLabel = 'Đổi prefix / tool / MCP';
          }
          tokensReloadedByMiss += uncachedIn;
          cacheMissEvents.push({
            step_index: stepIdx,
            turn_index: userTurnCount,
            cause: cacheMissCause,
            label: cacheMissLabel,
            reloaded_tokens: uncachedIn,
            input_tokens: totalIn,
            cache_hit_rate: Math.round((cachedIn / totalIn) * 1000) / 10,
            idle_gap_seconds: idleGapSeconds,
            from_model: prevModelName,
            to_model: modelUsed,
          });
        }
      }
      prevContextStep = {
        step_index: stepIdx,
        timestamp: tsSec,
        model: modelUsed,
        input_tokens: totalIn,
        role: stepRole,
      };
      if (orchestratorDetected) {
        prevContextStepByRole[currentPhase] = prevContextStep;
      }
    }

    const stepObj = {
      step_index: stepIdx,
      turn_index: userTurnCount,
      timestamp: tsSec,
      type: stepType,
      status: statusStr,
      model: modelUsed,
      role: stepRole,
      orchestrator_handoff: isPhaseHandoff,
      handoff_from_role: handoffFromRole,
      has_usage: totalTok > 0,
      input_tokens: totalIn,
      uncached_input_tokens: uncachedIn,
      cached_tokens: cachedIn,
      output_tokens: outTok,
      total_tokens: totalTok,
      delta_context: deltaCtx,
      cache_hit_rate: totalIn > 0 ? Math.round((cachedIn / totalIn) * 1000) / 10 : 0,
      duration_ms: durationMs,
      idle_gap_seconds: idleGapSeconds,
      model_switched: modelSwitched,
      prev_model: prevModelName,
      cache_miss: cacheMiss,
      cache_miss_cause: cacheMissCause,
      cache_miss_label: cacheMissLabel,
      after_compaction: justCompacted,
      cum_tokens: cumTokens,
      tool_details: toolDetails,
      preview,
      error: errText ? truncate(errText, 240) : '',
    };

    steps.push(stepObj);
    if (totalTok > 0) tokenSteps.push(stepObj);
    if (isModelStep) modelSteps.push(stepObj);

    if (orchestratorDetected && hasExitPlanModeCall(step.tool_calls)) {
      currentPhase = 'executor';
    }
  }

  flushPendingSubagents(pendingSubagentBatch, pendingSubagentIds, subagentInvocations);

  const totalInAll = totalUncachedIn + totalCachedIn;
  const totalAll = totalInAll + totalOut;
  const cacheHitPct = totalInAll > 0 ? Math.round((totalCachedIn / totalInAll) * 1000) / 10 : 0;

  const modelsList = Array.from(modelsMap.values()).sort(
    (a, b) => b.total_tokens - a.total_tokens || b.steps - a.steps,
  );
  const primaryModel = modelsList.length > 0 ? modelsList[0].model : lastModel || 'unknown';
  const activeModel = lastModel || primaryModel;
  const contextWindow = resolveContextWindow(activeModel, cfg.contextWindows);
  const effectivePerfCrit = Math.min(cfg.perfCrit, Math.round(contextWindow * 0.9));
  const effectivePerfWarn = Math.min(cfg.perfWarn, effectivePerfCrit);

  const plannerBurn = roleAcc.planner.uncachedInputTokens + roleAcc.planner.outputTokens;
  const executorBurn = roleAcc.executor.uncachedInputTokens + roleAcc.executor.outputTokens;
  const totalRoleBurn = plannerBurn + executorBurn;
  const orchestrator = orchestratorDetected
    ? {
        enabled: true,
        active_phase: currentPhase,
        handoff_count: handoffCount,
        planner: finalizeRoleSummary(
          roleAcc.planner,
          totalRoleBurn,
          totalAll,
          roleAcc.planner.lastModel || 'unknown',
          cfg.contextWindows,
        ),
        executor: finalizeRoleSummary(
          roleAcc.executor,
          totalRoleBurn,
          totalAll,
          roleAcc.executor.lastModel || 'unknown',
          cfg.contextWindows,
        ),
      }
    : {
        enabled: false,
        active_phase: '',
        handoff_count: 0,
        planner: null,
        executor: null,
      };

  const toolsList = Array.from(toolsMap.entries())
    .map(([name, count]) => ({ name, count }))
    .sort((a, b) => b.count - a.count || a.name.localeCompare(b.name));
  const skillsList = Array.from(skillsMap.values())
    .map((sk) => {
      const turns = Array.from(sk._turnsSet).sort((a, b) => a - b);
      return {
        name: sk.name,
        source: sk.source,
        count: sk.count,
        first_turn: turns.length > 0 ? turns[0] : 0,
        last_turn: turns.length > 0 ? turns[turns.length - 1] : 0,
        turns,
        first_step_index: sk.first_step_index,
        last_step_index: sk.last_step_index,
        first_timestamp: sk.first_timestamp,
        last_timestamp: sk.last_timestamp,
        in_latest_turn: Boolean(userTurnCount > 0 && turns.includes(userTurnCount)),
      };
    })
    .sort(
      (a, b) =>
        b.last_step_index - a.last_step_index ||
        a.name.localeCompare(b.name) ||
        a.source.localeCompare(b.source),
    );
  const latestTurnSkills = Array.from(new Set(skillsList.filter((s) => s.in_latest_turn).map((s) => s.name)));
  const turnsList = Array.from(turnsMap.keys())
    .sort((a, b) => a - b)
    .map((k) => turnsMap.get(k));

  const optimum = analyzeOptimum(
    tokenSteps,
    peakCtx,
    cacheHitPct,
    userTurnCount,
    contextWindow,
    effectivePerfWarn,
    effectivePerfCrit,
    compactionPending ? { pending: true, ...(lastCompaction || {}) } : null,
  );
  const tokenTrend = analyzeTokenTrend(tokenSteps);
  const runway = computeContextRunway(
    tokenSteps,
    optimum.current_context,
    effectivePerfWarn,
    effectivePerfCrit,
    compactionPending,
    lastCompletedCompactionStepIdx,
    firstMeteredStepIdx,
  );

  return {
    ok: true,
    default_lang: cfg.defaultLang,
    session_id: sessionId,
    title: title || `Session ${String(sessionId).slice(0, 8)}`,
    last_prompt: truncate(lastPrompt, 160),
    primary_model: primaryModel,
    last_model: activeModel,
    context_window: contextWindow,
    ctx_window_pct: optimum.ctx_window_pct,
    perf_warn: effectivePerfWarn,
    perf_crit: effectivePerfCrit,
    config_perf_warn: cfg.perfWarn,
    config_perf_crit: cfg.perfCrit,
    perf_zone: optimum.perf_zone,
    compaction_pending: compactionPending,
    compaction_count: compactionCount,
    last_compaction: lastCompaction,
    compactions,
    orchestrator,
    runway,
    first_timestamp: firstTs,
    last_timestamp: lastTs,
    last_step_timestamp: lastTokenTs || lastTs,
    duration_seconds: firstTs && lastTs ? Math.max(0, lastTs - firstTs) : 0,
    user_turn_count: userTurnCount,
    token_step_count: tokenSteps.length,
    model_step_count: modelSteps.length,
    total_step_count: steps.length,
    tool_call_count: toolCallCount,
    error_count: errorCount,
    cache_miss_count: cacheMissEvents.length,
    tokens_reloaded_by_miss: tokensReloadedByMiss,
    model_switch_count: modelSwitchCount,
    cache_miss_events: cacheMissEvents,
    totals: {
      input_tokens: totalInAll,
      uncached_input_tokens: totalUncachedIn,
      cached_tokens: totalCachedIn,
      output_tokens: totalOut,
      total_tokens: totalAll,
      tokens_saved_by_cache: totalCachedIn,
      cache_hit_pct: cacheHitPct,
      cache_miss_count: cacheMissEvents.length,
      tokens_reloaded_by_miss: tokensReloadedByMiss,
      model_switch_count: modelSwitchCount,
      base_context: optimum.base_context,
      current_context: optimum.current_context,
      is_estimated_context: compactionPending,
      session_growth: optimum.session_growth,
      peak_context: peakCtx,
      context_window: contextWindow,
      ctx_window_pct: optimum.ctx_window_pct,
      perf_warn: effectivePerfWarn,
      perf_crit: effectivePerfCrit,
      perf_zone: optimum.perf_zone,
      tokens_per_turn: userTurnCount > 0 ? Math.round(totalAll / userTurnCount) : totalAll,
    },
    optimum,
    token_trend: tokenTrend,
    models: modelsList,
    tools: toolsList,
    skills_count: skillsList.length,
    latest_turn_skills: latestTurnSkills,
    skills: skillsList,
    subagent_invocations: subagentInvocations,
    turns: turnsList,
    steps: modelSteps,
  };
}

export async function analyzeTranscriptFile(transcriptPath, sessionId, config = DEFAULT_CONFIG) {
  if (!isValidConversationId(sessionId)) {
    return { ok: false, error: 'no-conversation' };
  }
  const cleanId = sessionId.trim();
  try {
    const fileStat = await stat(transcriptPath);
    if (!fileStat.isFile() || fileStat.size === 0) {
      return { ok: false, error: 'no-transcript', session_id: cleanId };
    }
    const raw = await readFile(transcriptPath, 'utf8');
    return analyzeTranscriptText(raw, cleanId, config);
  } catch (err) {
    if (err && err.code === 'ENOENT') {
      return { ok: false, error: 'no-transcript', session_id: cleanId };
    }
    return {
      ok: false,
      error: 'read-failed',
      message: `Không đọc được tệp nhật ký (${err?.code || 'IO_ERROR'}).`,
    };
  }
}

export function clampHistoryLimit(rawLimit, defaultLimit = 8, maxLimit = 10) {
  const n = Number(rawLimit);
  if (!Number.isFinite(n) || n < 1) return defaultLimit;
  return Math.min(maxLimit, Math.max(1, Math.trunc(n)));
}

export function summarizeSessionHistory(items, currentSessionId = '') {
  const cleanCurrent = isValidConversationId(currentSessionId) ? currentSessionId.trim().toLowerCase() : '';
  const sessions = (Array.isArray(items) ? items : []).map((item) => {
    const sid = String(item?.session_id || '').trim();
    return {
      ...item,
      is_current: Boolean(cleanCurrent && sid.toLowerCase() === cleanCurrent),
    };
  });

  const metered = sessions.filter((s) => Number(s.base_context) > 0 && Number(s.peak_context) > 0);
  const avgBase =
    metered.length > 0
      ? Math.round(metered.reduce((sum, s) => sum + Number(s.base_context), 0) / metered.length)
      : 0;
  const avgPeak =
    metered.length > 0
      ? Math.round(metered.reduce((sum, s) => sum + Number(s.peak_context), 0) / metered.length)
      : 0;

  const currentMetered = metered.find((s) => s.is_current) || null;
  const prevMetered = metered.filter((s) => !s.is_current);
  const prevAvgBase =
    prevMetered.length > 0
      ? Math.round(prevMetered.reduce((sum, s) => sum + Number(s.base_context), 0) / prevMetered.length)
      : null;
  const baseDeltaPct =
    currentMetered && prevAvgBase !== null && prevAvgBase > 0
      ? Math.round(((Number(currentMetered.base_context) - prevAvgBase) / prevAvgBase) * 1000) / 10
      : null;

  return {
    sessions,
    summary: {
      count: sessions.length,
      metered_count: metered.length,
      avg_base_context: avgBase,
      avg_peak_context: avgPeak,
      prev_count: prevMetered.length,
      prev_avg_base_context: prevAvgBase,
      base_delta_pct: baseDeltaPct,
    },
  };
}

export async function scanRecentSessions(
  brainSources,
  { limit = 8, currentSessionId = '', config = DEFAULT_CONFIG, readReport = null, getCachedTitle = null } = {},
) {
  const safeLimit = clampHistoryLimit(limit, 8, 10);
  const candidatesMap = new Map();

  for (const src of Array.isArray(brainSources) ? brainSources : []) {
    if (!src || typeof src.dir !== 'string' || !src.dir) continue;
    let entries;
    try {
      entries = await readdir(src.dir, { withFileTypes: true });
    } catch {
      continue;
    }

    for (const entry of entries) {
      if (!entry || entry.isSymbolicLink() || !entry.isDirectory()) continue;
      if (!isValidConversationId(entry.name)) continue;

      const cleanId = entry.name.trim();
      const normKey = cleanId.toLowerCase();
      const transcriptPath = join(src.dir, cleanId, '.system_generated', 'logs', 'transcript.jsonl');
      let st;
      try {
        st = await lstat(transcriptPath);
      } catch {
        continue;
      }
      if (!st.isFile() || st.isSymbolicLink() || st.size === 0) continue;

      const existing = candidatesMap.get(normKey);
      if (!existing || st.mtimeMs > existing.mtime_ms) {
        candidatesMap.set(normKey, {
          session_id: cleanId,
          source: src.name || 'antigravity',
          path: transcriptPath,
          mtime_ms: st.mtimeMs,
          size: st.size,
        });
      }
    }
  }

  const sorted = Array.from(candidatesMap.values()).sort(
    (a, b) => b.mtime_ms - a.mtime_ms || a.session_id.localeCompare(b.session_id),
  );

  const items = [];
  const maxAttempts = Math.min(sorted.length, safeLimit * 4);
  for (let i = 0; i < maxAttempts && items.length < safeLimit; i++) {
    const cand = sorted[i];
    let report;
    try {
      report =
        typeof readReport === 'function'
          ? await readReport(cand)
          : await analyzeTranscriptFile(cand.path, cand.session_id, config);
    } catch {
      continue;
    }
    if (!report || !report.ok) continue;
    if (Number(report.user_turn_count || 0) < 1) continue;

    const cachedTitle = typeof getCachedTitle === 'function' ? getCachedTitle(cand.session_id) : null;
    const baseCtx = Number(report.totals?.base_context || 0);
    const peakCtx = Number(report.totals?.peak_context || 0);
    const currCtx = Number(report.totals?.current_context || 0);
    const perfWarn = Number(report.perf_warn || DEFAULT_CONFIG.perfWarn);
    const perfCrit = Number(report.perf_crit || DEFAULT_CONFIG.perfCrit);

    items.push({
      session_id: cand.session_id,
      title: cachedTitle || report.title || `Session ${cand.session_id.slice(0, 8)}`,
      title_source: cachedTitle ? 'api' : report.title_source || 'transcript',
      transcript_source: cand.source,
      mtime_ms: cand.mtime_ms,
      model: report.last_model || report.primary_model || 'unknown',
      base_context: baseCtx,
      peak_context: peakCtx,
      current_context: currCtx,
      cache_hit_pct: Number(report.totals?.cache_hit_pct || 0),
      cache_miss_count: Number(report.cache_miss_count || 0),
      perf_warn: perfWarn,
      perf_crit: perfCrit,
      perf_zone: computePerfZone(peakCtx, perfWarn, perfCrit),
      user_turn_count: Number(report.user_turn_count || 0),
      token_step_count: Number(report.token_step_count || 0),
    });
  }

  const { sessions, summary } = summarizeSessionHistory(items, currentSessionId);
  return {
    ok: true,
    limit: safeLimit,
    sessions,
    summary,
  };
}

export function computeEffectiveRunState(parentRunState, subagentsSummary = null) {
  const parent = normalizeRunState(parentRunState);
  if (parent === 'running') return 'running';
  if (parent === 'cancelling') return 'cancelling';
  const activeSubs =
    safeNonNegInt(subagentsSummary?.running_count) + safeNonNegInt(subagentsSummary?.cancelling_count);
  if (activeSubs > 0) return 'waiting_subagent';
  if (parent === 'idle') return 'idle';
  return 'unknown';
}

function runStatePriority(state) {
  if (state === 'running') return 0;
  if (state === 'cancelling') return 1;
  if (state === 'idle') return 2;
  return 3;
}

function compareSubagentNodes(a, b) {
  const pa = runStatePriority(a.run_state);
  const pb = runStatePriority(b.run_state);
  if (pa !== pb) return pa - pb;
  const ua = Number(a.updated_at_ms) || 0;
  const ub = Number(b.updated_at_ms) || 0;
  if (ub !== ua) return ub - ua;
  const sa = Number(a.started_at_ms) || 0;
  const sb = Number(b.started_at_ms) || 0;
  if (sb !== sa) return sb - sa;
  return String(a.id || '').localeCompare(String(b.id || ''));
}

function indexInvocationsById(invocations) {
  const map = new Map();
  if (!Array.isArray(invocations)) return map;
  for (const inv of invocations) {
    if (!inv || typeof inv !== 'object') continue;
    const cid = String(inv.conversation_id || '').trim();
    if (!isValidConversationId(cid)) continue;
    const key = cid.toLowerCase();
    if (!map.has(key)) map.set(key, inv);
  }
  return map;
}

function makeEmptySubagentsSummary(available = false, source = 'rpc') {
  return {
    available,
    source,
    total: 0,
    running_count: 0,
    cancelling_count: 0,
    idle_count: 0,
    truncated: false,
    total_burn_tokens: 0,
    tree_burn_tokens: 0,
    total_tokens: 0,
    total_steps: 0,
    total_tool_calls: 0,
    distinct_models: [],
    items: [],
  };
}

export async function collectSubagentTree(
  rootConversationId,
  {
    fetchChildren = null,
    readChildReport = null,
    parentInvocations = [],
    maxDepth = 2,
    maxDepth2Parents = 8,
    maxTotal = 25,
  } = {},
) {
  if (!isValidConversationId(rootConversationId)) {
    return makeEmptySubagentsSummary(false, 'rpc');
  }
  const cleanRoot = rootConversationId.trim();
  const safeMaxDepth = Math.max(1, Math.min(2, Math.trunc(Number(maxDepth) || 2)));
  const rawMaxD2 = Number(maxDepth2Parents);
  const safeMaxD2Parents = Number.isFinite(rawMaxD2) ? Math.max(0, Math.trunc(rawMaxD2)) : 8;
  const safeMaxTotal = Math.max(1, Math.trunc(Number(maxTotal) || 25));

  const seenIds = new Set([cleanRoot.toLowerCase()]);
  const reportCache = new Map();
  const invByParent = new Map();
  invByParent.set(cleanRoot.toLowerCase(), indexInvocationsById(parentInvocations));

  const safeFetchChildren = async (parentId) => {
    if (typeof fetchChildren !== 'function') return null;
    try {
      const res = await fetchChildren(parentId);
      return Array.isArray(res) ? res : null;
    } catch {
      return null;
    }
  };

  const safeReadReport = async (childId) => {
    const key = childId.toLowerCase();
    if (reportCache.has(key)) return reportCache.get(key);
    let rep = null;
    if (typeof readChildReport === 'function') {
      try {
        const res = await readChildReport(childId);
        rep = res && res.ok ? res : null;
      } catch {
        rep = null;
      }
    }
    reportCache.set(key, rep);
    return rep;
  };

  const toNode = (rec, parentId, depth) => ({
    id: rec.id,
    parent_id: parentId,
    depth,
    rpc_title: typeof rec.title === 'string' && !RAW_VOICE_XML_RE.test(rec.title) ? collapseWs(rec.title) : '',
    run_state: normalizeRunState(rec.run_state),
    started_at_ms: parseIsoMs(rec.create_time) || 0,
    updated_at_ms: parseIsoMs(rec.update_time) || 0,
  });

  let available = false;
  let source = 'rpc';
  const depth1Nodes = [];
  const rawDepth1 = await safeFetchChildren(cleanRoot);

  if (rawDepth1 !== null) {
    available = true;
    source = 'rpc';
    for (const rec of rawDepth1) {
      if (!rec || !isValidConversationId(rec.id)) continue;
      const key = rec.id.toLowerCase();
      if (seenIds.has(key)) continue;
      seenIds.add(key);
      depth1Nodes.push(toNode(rec, cleanRoot, 1));
    }
  } else {
    available = false;
    source = 'transcript';
    const rootInvMap = invByParent.get(cleanRoot.toLowerCase());
    for (const inv of rootInvMap.values()) {
      const key = inv.conversation_id.toLowerCase();
      if (seenIds.has(key)) continue;
      seenIds.add(key);
      depth1Nodes.push({
        id: inv.conversation_id,
        parent_id: cleanRoot,
        depth: 1,
        rpc_title: '',
        run_state: 'unknown',
        started_at_ms: Number(inv.timestamp) > 0 ? Number(inv.timestamp) * 1000 : 0,
        updated_at_ms: 0,
      });
    }
  }

  depth1Nodes.sort(compareSubagentNodes);

  const depth2Nodes = [];
  if (available && safeMaxDepth >= 2 && safeMaxD2Parents > 0 && depth1Nodes.length > 0) {
    const parentsToExpand = depth1Nodes.slice(0, safeMaxD2Parents);
    const expanded = await Promise.allSettled(
      parentsToExpand.map(async (node) => {
        const [rep, kids] = await Promise.all([
          safeReadReport(node.id),
          safeFetchChildren(node.id),
        ]);
        return { node, rep, kids };
      }),
    );
    for (const res of expanded) {
      if (res.status !== 'fulfilled') continue;
      const { node, rep, kids } = res.value;
      if (rep && Array.isArray(rep.subagent_invocations)) {
        invByParent.set(node.id.toLowerCase(), indexInvocationsById(rep.subagent_invocations));
      }
      if (!Array.isArray(kids)) continue;
      for (const rec of kids) {
        if (!rec || !isValidConversationId(rec.id)) continue;
        const key = rec.id.toLowerCase();
        if (seenIds.has(key)) continue;
        seenIds.add(key);
        depth2Nodes.push(toNode(rec, node.id, 2));
      }
    }
  }

  const allNodes = [...depth1Nodes, ...depth2Nodes];
  if (allNodes.length === 0) {
    return makeEmptySubagentsSummary(available, source);
  }

  let runningCount = 0;
  let cancellingCount = 0;
  let idleCount = 0;
  for (const n of allNodes) {
    if (n.run_state === 'running') runningCount += 1;
    else if (n.run_state === 'cancelling') cancellingCount += 1;
    else if (n.run_state === 'idle') idleCount += 1;
  }

  const prioritized = allNodes.slice().sort(compareSubagentNodes);
  const selected = prioritized.slice(0, safeMaxTotal);
  const truncated = allNodes.length > selected.length;

  await Promise.allSettled(selected.map((node) => safeReadReport(node.id)));

  // Order selected nodes cleanly: depth-1 ordered by priority, each followed immediately by its depth-2 children.
  const selectedIdSet = new Set(selected.map((n) => n.id.toLowerCase()));
  const selectedD1 = selected.filter((n) => n.depth === 1).sort(compareSubagentNodes);
  const d2ByParent = new Map();
  for (const n of selected) {
    if (n.depth !== 2) continue;
    const pk = n.parent_id.toLowerCase();
    if (!d2ByParent.has(pk)) d2ByParent.set(pk, []);
    d2ByParent.get(pk).push(n);
  }
  const ordered = [];
  for (const d1 of selectedD1) {
    ordered.push(d1);
    const kids = d2ByParent.get(d1.id.toLowerCase());
    if (kids) {
      kids.sort(compareSubagentNodes);
      for (const k of kids) ordered.push(k);
    }
  }
  for (const n of selected) {
    if (n.depth === 2 && !selectedIdSet.has(n.parent_id.toLowerCase())) {
      ordered.push(n);
    }
  }

  let totalBurnTokens = 0;
  let totalTokens = 0;
  let totalSteps = 0;
  let totalToolCalls = 0;
  const modelsSeen = [];
  const modelsSet = new Set();

  const items = ordered.map((node) => {
    const rep = reportCache.get(node.id.toLowerCase()) || null;
    const parentInvMap = invByParent.get(node.parent_id.toLowerCase());
    const inv = parentInvMap ? parentInvMap.get(node.id.toLowerCase()) : null;

    const rawRepTitle = rep && typeof rep.title === 'string' ? collapseWs(rep.title) : '';
    const repTitle =
      rawRepTitle && !GENERIC_SESSION_TITLE_RE.test(rawRepTitle) && !RAW_VOICE_XML_RE.test(rawRepTitle)
        ? rawRepTitle
        : '';

    const label =
      (inv && inv.role) ||
      node.rpc_title ||
      repTitle ||
      `Subagent #${node.id.slice(0, 8)}`;

    const rawModel = rep ? String(rep.last_model || rep.primary_model || '').trim() : '';
    const model = rawModel && rawModel !== 'unknown' ? rawModel : '';
    if (model && !modelsSet.has(model)) {
      modelsSet.add(model);
      modelsSeen.push(model);
    }

    const uncachedIn = safeNonNegInt(rep?.totals?.uncached_input_tokens);
    const outTok = safeNonNegInt(rep?.totals?.output_tokens);
    const burnTokens = uncachedIn + outTok;
    const nodeTotalTokens = safeNonNegInt(rep?.totals?.total_tokens);
    const steps = safeNonNegInt(rep?.model_step_count);
    const toolCalls = safeNonNegInt(rep?.tool_call_count);
    const errors = safeNonNegInt(rep?.error_count);
    const peakContext = safeNonNegInt(rep?.totals?.peak_context);
    const cacheHitPct = Number.isFinite(Number(rep?.totals?.cache_hit_pct))
      ? Math.max(0, Math.round(Number(rep.totals.cache_hit_pct) * 10) / 10)
      : 0;

    totalBurnTokens += burnTokens;
    totalTokens += nodeTotalTokens;
    totalSteps += steps;
    totalToolCalls += toolCalls;

    return {
      id: node.id,
      parent_id: node.parent_id,
      depth: node.depth,
      label: truncate(label, 120),
      type_name: inv?.type_name || '',
      requested_model: inv?.requested_model || '',
      run_state: node.run_state,
      model,
      steps,
      tool_calls: toolCalls,
      errors,
      burn_tokens: burnTokens,
      total_tokens: nodeTotalTokens,
      peak_context: peakContext,
      cache_hit_pct: cacheHitPct,
      started_at_ms: node.started_at_ms || (rep?.first_timestamp ? rep.first_timestamp * 1000 : 0),
      updated_at_ms: node.updated_at_ms || (rep?.last_timestamp ? rep.last_timestamp * 1000 : 0),
    };
  });

  return {
    available,
    source,
    total: allNodes.length,
    running_count: runningCount,
    cancelling_count: cancellingCount,
    idle_count: idleCount,
    truncated,
    total_burn_tokens: totalBurnTokens,
    tree_burn_tokens: totalBurnTokens,
    total_tokens: totalTokens,
    total_steps: totalSteps,
    total_tool_calls: totalToolCalls,
    distinct_models: modelsSeen,
    items,
  };
}
