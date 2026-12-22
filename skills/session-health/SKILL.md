---
name: session-health
description: Check real-time Pure Token context health, context growth, Cache Hit Rate, cache miss forensics, top 3 heaviest context-growth steps, and actionable recommendations (/compact or start a new chat) for the current Antigravity session. Trigger when the user calls /session-health or asks about token usage, context bloat, heaviest steps, or session health.
---

# Session Health (`/session-health`)

Diagnose Pure Token context health for the active conversation (shares the exact same analyzer and thresholds as the **Session Pulse** Side Panel; works across **Antigravity App**, **Antigravity IDE / VS Code**, and **`agy` CLI**).

## Execution Procedure (Mandatory — 1 Read-Only Command)

1. **Do NOT read the raw `transcript.jsonl` file into chat context** (reading it directly inflates the context you are trying to measure).
2. Run only the local read-only helper script located alongside this skill:

```bash
node "<skill-dir>/scripts/check_health.mjs"
```

- The script automatically reads the active session UUID from `ANTIGRAVITY_CONVERSATION_ID`.
- If `ANTIGRAVITY_CONVERSATION_ID` is not set in the shell, pass `--conversation-id <UUID>` explicitly.
- Strictly local and read-only (`transcript.jsonl` + `config.json`, plus optional loopback-only `ConversationService` RPC via `ANTIGRAVITY_LS_ADDRESS` for live state and subagent metadata; zero external network calls, zero file writes or deletes).

## Response Format

Reply concisely in the **same language as the user's message** (e.g., English or Vietnamese) using 3 scannable sections:

1. **Session Health Overview:**
   - **Title & Model:** `title` · `active_model`
   - **Current Context:** `current_context / context_window` (`ctx_window_pct%`) — zone label (`green` = Healthy / `yellow` = High / `red` = Overloaded)
   - **Context Split:** `Base Context (Step 1): base_context` · `Growth: +session_growth`
   - **Health & Cache:** `Health: health_score/100 (health_label)` · `Cache Hit Rate: cache_hit_pct%` (`tokens_saved_by_cache` tokens saved) · `user_turns turns / model_steps steps / tool_calls tools`
   - **Cache Misses & Model Switches (only when > 0):** if `cache_miss_count > 0` or `model_switch_count > 0`, add one concise line showing `cache_miss_count` (`tokens_reloaded_by_miss` tokens reloaded), `model_switch_count`, and the recent causes from `cache_miss_events`.
   - **Planner vs Executor Split (only when `orchestrator.enabled` is true):** show `orchestrator.active_phase`, `orchestrator.handoff_count`, and a concise 2-row comparison of `planner` vs `executor` (`model`, `steps`, `burn_tokens` & `burn_share_pct%`, `cache_hit_pct%`).
   - **Context Runway & Compactions (when available):** if `runway.status` is `projected`, `warn_reached`, `overloaded`, or `stable`, show average `+tok/turn` and estimated turns to Warn/Overload. If `compaction_count > 0`, mention the latest compaction savings from `compactions`.
   - **Live Status (`live_state`):** when `live_state.available` is `true` or `live_state.effective_run_state !== "unknown"`, show the active state (`running`, `waiting_subagent`, `cancelling`, or `idle`) and `live_state.active_subagents`.
   - **Subagents (`subagents`, only when `subagents.total > 0`):** show total count (depth 1–2), running count, distinct models (`subagents.distinct_models`), subagent burn (`subagents.total_burn_tokens`), and total tree burn (`subagents.tree_burn_tokens`).
2. **Top 3 Context-Growth Steps (`top_heavy_steps`):**
   - List each step concisely: `Step #step_index (Turn turn_index)` · `+delta_context` (`uncached_input_tokens` new, `cache_hit_rate%` cache) · primary tool names if present.
   - If `top_heavy_steps` is empty, note that the session has no metered token steps yet.
3. **Recommended Action (`recommendation`):**
   - `green` -> Continue working normally.
   - `yellow` -> Watch context growth; consider `/compact` or saving a handoff while cache is still warm before a long break.
   - `red` -> Save a handoff while cache is still warm and start a fresh chat to avoid quality degradation.
   - **Side Panel Pill Guard:** The Side Panel pill (`[Session Pulse](sidecar://session-pulse/pulse/)`) **only works in Antigravity Desktop App**. In **Antigravity IDE / VS Code** or CLI, **do not include** any `sidecar://...` pill so users are not misled by an unclickable link.

## Safe Error Handling
- If the script returns `{ "ok": false, "error": "no-conversation" }` -> inform the user that the current conversation UUID could not be detected and suggest passing `--conversation-id`.
- If the script returns `{ "ok": false, "error": "no-transcript" }` -> inform the user that no `transcript.jsonl` exists yet for this session.
- Never fabricate token numbers and never estimate USD/VND costs (100% Pure Token).
