// Persistent local preferences store for Session Pulse.
// Stores user UI settings (language, handoff prompt, thresholds, appearance, viewMode)
// outside the plugin install directory so updates never overwrite user settings.

import { mkdir, readFile, rename, rm, writeFile } from 'node:fs/promises';
import { homedir } from 'node:os';
import { dirname, isAbsolute, join, resolve } from 'node:path';

export const MAX_CUSTOM_HANDOFF_CHARS = 16_384;
const HEX_COLOR_RE = /^#[0-9a-f]{6}$/i;
const VALID_ACCENT_PRESETS = new Set(['blue', 'emerald', 'violet', 'amber', 'rose', 'custom']);
const VALID_THEME_MODES = new Set(['auto', 'light', 'dark']);
const VALID_HANDOFF_PRESETS = new Set(['universal', 'file', 'custom']);
const VALID_PATCH_KEYS = ['lang', 'viewMode', 'handoff', 'thresholds', 'appearance'];

export const DEFAULT_PREFERENCES = Object.freeze({
  version: 1,
  lang: null,
  viewMode: null,
  handoff: null,
  thresholds: null,
  appearance: null,
});

function isCleanAbsolutePath(raw) {
  if (typeof raw !== 'string') return false;
  const trimmed = raw.trim();
  if (!trimmed || trimmed !== raw || /[\0,;]/.test(trimmed)) return false;
  return isAbsolute(trimmed);
}

/**
 * Resolve the persistent preferences file path outside the plugin directory.
 * Prefers Antigravity's per-sidecar executable data dir, falling back to ~/.gemini/config/.
 */
export function resolvePreferencesPath({ env = process.env, home = homedir() } = {}) {
  if (isCleanAbsolutePath(env?.SESSION_PULSE_PREFERENCES_PATH)) {
    return resolve(env.SESSION_PULSE_PREFERENCES_PATH);
  }
  if (isCleanAbsolutePath(env?.ANTIGRAVITY_EXECUTABLE_DATA_DIR)) {
    return join(resolve(env.ANTIGRAVITY_EXECUTABLE_DATA_DIR), 'preferences.json');
  }
  const geminiDir = isCleanAbsolutePath(env?.ANTIGRAVITY_GEMINI_DIR)
    ? resolve(env.ANTIGRAVITY_GEMINI_DIR)
    : join(home, '.gemini');
  return join(geminiDir, 'config', 'session-pulse-preferences.json');
}

/**
 * Parse a POST /api/preferences/save request payload delivered by sidecar_sdk.
 */
export function parsePrefsPayload(data) {
  if (!data) return null;
  if (typeof data === 'string') {
    try {
      return JSON.parse(data);
    } catch {
      return null;
    }
  }
  if (typeof data === 'object' && typeof data.payload === 'string') {
    try {
      return JSON.parse(data.payload);
    } catch {
      return null;
    }
  }
  return data;
}

function validHex(val) {
  return typeof val === 'string' && HEX_COLOR_RE.test(val.trim()) ? val.trim().toLowerCase() : '';
}

function normalizeAppearance(raw, { strict = false } = {}) {
  if (raw === null) return { value: null };
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return strict ? { error: 'invalid-appearance' } : { value: undefined };
  }
  if (strict) {
    if (raw.themeMode !== undefined && !VALID_THEME_MODES.has(raw.themeMode)) {
      return { error: 'invalid-theme-mode' };
    }
    if (raw.preset !== undefined && !VALID_ACCENT_PRESETS.has(raw.preset)) {
      return { error: 'invalid-accent-preset' };
    }
  }
  const themeMode = VALID_THEME_MODES.has(raw.themeMode) ? raw.themeMode : 'auto';
  const preset = VALID_ACCENT_PRESETS.has(raw.preset) ? raw.preset : 'blue';
  return {
    value: {
      themeMode,
      preset,
      accentColor: validHex(raw.accentColor),
      chartCache: validHex(raw.chartCache),
      chartNew: validHex(raw.chartNew),
      chartOut: validHex(raw.chartOut),
    },
  };
}

function normalizeHandoff(raw, { strict = false } = {}) {
  if (raw === null) return { value: null };
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return strict ? { error: 'invalid-handoff' } : { value: undefined };
  }
  if (strict && raw.preset !== undefined && !VALID_HANDOFF_PRESETS.has(raw.preset)) {
    return { error: 'invalid-handoff-preset' };
  }
  const preset = VALID_HANDOFF_PRESETS.has(raw.preset) ? raw.preset : 'universal';
  const custom = typeof raw.custom === 'string' ? raw.custom : '';
  if (custom.length > MAX_CUSTOM_HANDOFF_CHARS) {
    if (strict) return { error: 'custom-too-long' };
    return { value: { preset, custom: custom.slice(0, MAX_CUSTOM_HANDOFF_CHARS) } };
  }
  return { value: { preset, custom } };
}

function normalizeThresholds(raw, { strict = false } = {}) {
  if (raw === null) return { value: null };
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return strict ? { error: 'invalid-thresholds' } : { value: undefined };
  }
  if (typeof raw.perfWarn === 'boolean' || typeof raw.perfCrit === 'boolean') {
    return strict ? { error: 'invalid-thresholds' } : { value: undefined };
  }
  const warn = Math.trunc(Number(raw.perfWarn));
  const crit = Math.trunc(Number(raw.perfCrit));
  if (!Number.isFinite(warn) || warn <= 0 || !Number.isFinite(crit) || crit < warn) {
    return strict ? { error: 'invalid-thresholds' } : { value: undefined };
  }
  return { value: { perfWarn: warn, perfCrit: crit } };
}

/**
 * Sanitize an arbitrary preferences JSON object loaded from disk.
 */
export function sanitizeStoredPreferences(raw) {
  const base = {
    version: 1,
    lang: null,
    viewMode: null,
    handoff: null,
    thresholds: null,
    appearance: null,
  };
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return base;

  if (raw.lang === 'en' || raw.lang === 'vi') base.lang = raw.lang;
  if (raw.viewMode === 'compact' || raw.viewMode === 'detail') base.viewMode = raw.viewMode;

  const h = normalizeHandoff(raw.handoff, { strict: false });
  if (h && h.value !== undefined) base.handoff = h.value;

  const t = normalizeThresholds(raw.thresholds, { strict: false });
  if (t && t.value !== undefined) base.thresholds = t.value;

  const a = normalizeAppearance(raw.appearance, { strict: false });
  if (a && a.value !== undefined) base.appearance = a.value;

  return base;
}

/**
 * Validate and apply a partial preferences update over existing stored preferences.
 */
export function mergePreferences(existing, patch) {
  if (!patch || typeof patch !== 'object' || Array.isArray(patch)) {
    return { ok: false, error: 'invalid-payload' };
  }
  const hasKnownKey = VALID_PATCH_KEYS.some((k) => Object.hasOwn(patch, k));
  if (!hasKnownKey) {
    return { ok: false, error: 'empty-patch' };
  }
  const next = sanitizeStoredPreferences(existing);

  if (Object.hasOwn(patch, 'lang')) {
    if (patch.lang === null) next.lang = null;
    else if (patch.lang === 'en' || patch.lang === 'vi') next.lang = patch.lang;
    else return { ok: false, error: 'invalid-lang' };
  }

  if (Object.hasOwn(patch, 'viewMode')) {
    if (patch.viewMode === null) next.viewMode = null;
    else if (patch.viewMode === 'compact' || patch.viewMode === 'detail') next.viewMode = patch.viewMode;
    else return { ok: false, error: 'invalid-view-mode' };
  }

  if (Object.hasOwn(patch, 'handoff')) {
    const h = normalizeHandoff(patch.handoff, { strict: true });
    if (h.error) return { ok: false, error: h.error };
    next.handoff = h.value;
  }

  if (Object.hasOwn(patch, 'thresholds')) {
    const t = normalizeThresholds(patch.thresholds, { strict: true });
    if (t.error) return { ok: false, error: t.error };
    next.thresholds = t.value;
  }

  if (Object.hasOwn(patch, 'appearance')) {
    const a = normalizeAppearance(patch.appearance, { strict: true });
    if (a.error) return { ok: false, error: a.error };
    next.appearance = a.value;
  }

  return { ok: true, preferences: next };
}

/**
 * Create a serialized, atomic-write preferences store backed by a local JSON file.
 */
export function createPreferencesStore(filePath = resolvePreferencesPath()) {
  let queue = Promise.resolve();

  async function readFromDisk() {
    try {
      const raw = await readFile(filePath, 'utf8');
      if (!raw || !raw.trim()) {
        return { ok: true, exists: false, preferences: { ...DEFAULT_PREFERENCES } };
      }
      const parsed = JSON.parse(raw);
      return { ok: true, exists: true, preferences: sanitizeStoredPreferences(parsed) };
    } catch (err) {
      if (err?.code === 'ENOENT' || err instanceof SyntaxError) {
        return { ok: true, exists: false, preferences: { ...DEFAULT_PREFERENCES } };
      }
      return {
        ok: false,
        exists: false,
        error: 'read-failed',
        message: err?.code || err?.message || 'READ_FAILED',
        preferences: { ...DEFAULT_PREFERENCES },
      };
    }
  }

  async function renameWithRetry(srcPath, dstPath) {
    const maxAttempts = 3;
    for (let i = 0; i < maxAttempts; i++) {
      try {
        await rename(srcPath, dstPath);
        return;
      } catch (err) {
        const retryable = err?.code === 'EPERM' || err?.code === 'EBUSY';
        if (!retryable || i === maxAttempts - 1) throw err;
        await new Promise((r) => setTimeout(r, 25 * (i + 1)));
      }
    }
  }

  async function writeAtomic(prefs) {
    const dir = dirname(filePath);
    await mkdir(dir, { recursive: true });
    const tmpPath = `${filePath}.${process.pid}.${Date.now()}.${Math.random().toString(16).slice(2)}.tmp`;
    try {
      await writeFile(tmpPath, JSON.stringify(prefs, null, 2) + '\n', 'utf8');
      await renameWithRetry(tmpPath, filePath);
    } catch (err) {
      await rm(tmpPath, { force: true }).catch(() => {});
      throw err;
    }
  }

  return {
    path: filePath,
    async load() {
      await queue;
      return readFromDisk();
    },
    update(patch) {
      const run = queue.then(async () => {
        const current = await readFromDisk();
        if (!current.ok) {
          return { ok: false, error: current.error, message: current.message };
        }
        const merged = mergePreferences(current.preferences, patch);
        if (!merged.ok) {
          return merged;
        }
        try {
          await writeAtomic(merged.preferences);
          return { ok: true, preferences: merged.preferences };
        } catch (err) {
          return {
            ok: false,
            error: 'write-failed',
            message: err?.code || err?.message || 'WRITE_FAILED',
          };
        }
      });
      queue = run.catch(() => {});
      return run;
    },
  };
}
