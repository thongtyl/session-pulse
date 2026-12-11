// Session Pulse v2.1.0 — Sidecar Backend (Pure Node.js, Zero External Deps)
// Reads active conversation transcript.jsonl on demand and scans up to 10 recent sessions
// read-only for /api/history, caching parsed results by transcript + config mtimeMs:size (max 30 sessions).

import { access, readFile, stat } from 'node:fs/promises';
import { homedir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Response, SidecarApp } from 'sidecar_sdk';
import {
  analyzeTranscriptFile,
  clampHistoryLimit,
  fetchConversationTitle,
  isValidConversationId,
  loadConfig,
  scanRecentSessions,
} from './analyzer.mjs';
import { createPreferencesStore, parsePrefsPayload, resolvePreferencesPath } from './preferences.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const HTML_PATH = join(HERE, 'index.html');
const CONFIG_PATH = join(HERE, 'config.json');
const ANALYZER_PATH = join(HERE, 'analyzer.mjs');
const prefsStore = createPreferencesStore(resolvePreferencesPath());

const GEMINI_DIR = process.env.ANTIGRAVITY_GEMINI_DIR || join(homedir(), '.gemini');
const BRAIN_SOURCES = [
  { name: 'antigravity', dir: join(GEMINI_DIR, 'antigravity', 'brain') },
  { name: 'antigravity-cli', dir: join(GEMINI_DIR, 'antigravity-cli', 'brain') },
];

const MAX_CACHE_SIZE = 30;
const TITLE_TTL_MS = 15_000;
const cache = new Map(); // conversationId -> { stamp, data }
const titleCache = new Map(); // conversationId -> { title, fetchedAt }

async function getApiTitle(conversationId) {
  if (!process.env.ANTIGRAVITY_LS_ADDRESS || !process.env.ANTIGRAVITY_CSRF_TOKEN) {
    return null;
  }
  const now = Date.now();
  const cached = titleCache.get(conversationId);
  if (cached && now - cached.fetchedAt < TITLE_TTL_MS) {
    titleCache.delete(conversationId);
    titleCache.set(conversationId, cached);
    return cached.title;
  }
  const title = await fetchConversationTitle(conversationId);
  titleCache.delete(conversationId);
  titleCache.set(conversationId, { title, fetchedAt: now });
  if (titleCache.size > MAX_CACHE_SIZE) {
    titleCache.delete(titleCache.keys().next().value);
  }
  return title;
}

function applyTitle(baseData, apiTitle) {
  if (apiTitle) {
    return {
      ...baseData,
      title: apiTitle,
      title_source: 'api',
    };
  }
  return {
    ...baseData,
    title_source: 'transcript',
  };
}

async function findTranscript(conversationId) {
  for (const src of BRAIN_SOURCES) {
    const candidate = join(src.dir, conversationId, '.system_generated', 'logs', 'transcript.jsonl');
    try {
      await access(candidate);
      return { path: candidate, source: src.name };
    } catch {
      // try next brain source
    }
  }
  return null;
}

async function fileStamp(filePath) {
  try {
    const s = await stat(filePath);
    if (!s.isFile()) return '-';
    return `${s.mtimeMs}:${s.size}`;
  } catch {
    return '-';
  }
}

async function getSessionReport(conversationId) {
  const prefsPromise = prefsStore.load();
  if (!isValidConversationId(conversationId)) {
    const prefsRes = await prefsPromise;
    return { ok: false, error: 'no-conversation', preferences: prefsRes.preferences };
  }
  const cleanId = conversationId.trim();
  const [found, prefsRes] = await Promise.all([findTranscript(cleanId), prefsPromise]);
  if (!found) {
    return { ok: false, error: 'no-transcript', session_id: cleanId, preferences: prefsRes.preferences };
  }

  const [tStamp, cStamp, aStamp] = await Promise.all([
    fileStamp(found.path),
    fileStamp(CONFIG_PATH),
    fileStamp(ANALYZER_PATH),
  ]);
  const stamp = `${tStamp}|${cStamp}|${aStamp}`;

  const cached = cache.get(cleanId);
  if (cached && cached.stamp === stamp) {
    // Refresh insertion order for LRU eviction
    cache.delete(cleanId);
    cache.set(cleanId, cached);
    const apiTitle = await getApiTitle(cleanId);
    return { ...applyTitle(cached.data, apiTitle), preferences: prefsRes.preferences };
  }

  const [config, apiTitle] = await Promise.all([
    loadConfig(CONFIG_PATH),
    getApiTitle(cleanId),
  ]);
  const report = await analyzeTranscriptFile(found.path, cleanId, config);
  if (!report.ok) {
    return { ...report, preferences: prefsRes.preferences };
  }

  const data = {
    ...report,
    transcript_source: found.source,
    updated_at: new Date().toISOString(),
  };

  cache.delete(cleanId);
  cache.set(cleanId, { stamp, data });
  if (cache.size > MAX_CACHE_SIZE) {
    cache.delete(cache.keys().next().value);
  }
  return { ...applyTitle(data, apiTitle), preferences: prefsRes.preferences };
}

async function getHistoryReport(rawLimit, currentConversationId) {
  const safeLimit = clampHistoryLimit(rawLimit, 8, 10);
  const [cStamp, aStamp, config] = await Promise.all([
    fileStamp(CONFIG_PATH),
    fileStamp(ANALYZER_PATH),
    loadConfig(CONFIG_PATH),
  ]);

  const readCachedReport = async (cand) => {
    const stamp = `${cand.mtime_ms}:${cand.size}|${cStamp}|${aStamp}`;
    const cached = cache.get(cand.session_id);
    if (cached && cached.stamp === stamp) {
      cache.delete(cand.session_id);
      cache.set(cand.session_id, cached);
      return cached.data;
    }
    const report = await analyzeTranscriptFile(cand.path, cand.session_id, config);
    if (!report.ok) return report;
    const data = {
      ...report,
      transcript_source: cand.source,
      updated_at: new Date().toISOString(),
    };
    cache.delete(cand.session_id);
    cache.set(cand.session_id, { stamp, data });
    if (cache.size > MAX_CACHE_SIZE) {
      cache.delete(cache.keys().next().value);
    }
    return data;
  };

  const getCachedTitleOnly = (sid) => {
    const entry = titleCache.get(sid);
    return entry && entry.title ? entry.title : null;
  };

  return scanRecentSessions(BRAIN_SOURCES, {
    limit: safeLimit,
    currentSessionId: currentConversationId || '',
    config,
    readReport: readCachedReport,
    getCachedTitle: getCachedTitleOnly,
  });
}

const app = new SidecarApp();

app.page('/', async () => new Response(await readFile(HTML_PATH, 'utf8'), {
  contentType: 'text/html; charset=utf-8',
  headers: { 'Cache-Control': 'no-store' },
}));

app.api('/api/session', async (data) => {
  try {
    return await getSessionReport(data?.conversationId);
  } catch (err) {
    return {
      ok: false,
      error: 'failed',
      message: `Lỗi nội bộ Sidecar (${err?.code || 'INTERNAL_ERROR'}).`,
    };
  }
}, 'GET');

app.api('/api/history', async (data) => {
  try {
    return await getHistoryReport(data?.limit, data?.conversationId);
  } catch (err) {
    return {
      ok: false,
      error: 'failed',
      message: `Lỗi đọc lịch sử phiên (${err?.code || 'INTERNAL_ERROR'}).`,
    };
  }
}, 'GET');

app.api('/api/preferences', async () => {
  try {
    const res = await prefsStore.load();
    if (!res.ok) {
      return new Response(JSON.stringify(res), {
        status: 500,
        contentType: 'application/json; charset=utf-8',
      });
    }
    return { ok: true, preferences: res.preferences };
  } catch (err) {
    return {
      ok: false,
      error: 'failed',
      message: `Lỗi đọc cài đặt (${err?.code || 'INTERNAL_ERROR'}).`,
    };
  }
}, 'GET');

app.api('/api/preferences/save', async (data) => {
  try {
    const patch = parsePrefsPayload(data);
    const result = await prefsStore.update(patch);
    if (!result.ok) {
      return new Response(JSON.stringify(result), {
        status: result.error === 'write-failed' || result.error === 'read-failed' ? 500 : 400,
        contentType: 'application/json; charset=utf-8',
      });
    }
    return { ok: true, preferences: result.preferences };
  } catch (err) {
    return {
      ok: false,
      error: 'failed',
      message: `Lỗi lưu cài đặt (${err?.code || 'INTERNAL_ERROR'}).`,
    };
  }
}, 'POST');

app.run();
