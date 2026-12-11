# Session Pulse

Real-time **Pure Token** context health monitor, cache hygiene forensics, multi-session history comparison, and one-click handoff assistant for **Google Antigravity**.

- **100% Local & Safe:** Reads local `transcript.jsonl` files read-only and persists only the plugin's own UI preferences locally (either `ANTIGRAVITY_EXECUTABLE_DATA_DIR/preferences.json` or `~/.gemini/config/session-pulse-preferences.json`). Zero outbound network calls, zero telemetry, zero external npm dependencies (Pure Node.js).
- **Pure Token Focus:** Tracks context window usage, Base Context (Step 1) vs. Session Growth, Cache Hit Rate, Cache Miss Forensics (`model_switch`, `context_reset`, `idle_timeout`, `prefix_changed`), and multi-session Base/Peak trends.
- **Bilingual UI:** Built-in `English` / `Tiếng Việt` toggle (defaults to `English`).
- **Universal Handoff Presets:** Copy a self-contained handoff prompt (`Universal`), project `File Handoff`, or your own `Custom` prompt.

---

## Compatibility

| Environment | Side Panel (`AUX_PANE`) | `/session-health` Skill |
| :--- | :---: | :---: |
| **Antigravity Desktop App** | Yes | Yes |
| **Antigravity IDE / VS Code** | Not supported by host | Yes |
| **`agy` CLI** | N/A | Yes |

---

## Quick Install (< 2 Minutes)

### Windows (PowerShell)
```powershell
cd session-pulse
.\install.ps1
```

### macOS / Linux
```bash
cd session-pulse
chmod +x install.sh
./install.sh
```

After installing:
1. Open **Antigravity Desktop App** -> **Customizations -> Installed** and enable **Session Pulse**.
2. Open the **Session Pulse** side panel from the right auxiliary pane, or type `/session-health` in chat (works on App, IDE, VS Code, and CLI).

---

## Configuration

Edit `sidecars/pulse/config.json` (or customize live in the Side Panel's **Settings** accordion):
- `defaultLang`: `"en"` or `"vi"`
- `perfWarn`: warning threshold in tokens (default: `150000`)
- `perfCrit`: overload threshold in tokens (default: `300000`)
- `contextWindows`: model context limits (`gemini`, `claude`, `gpt`, `default`)

---

## Running Tests

Requires Node.js 20+ (zero `npm install` needed):

```bash
node --test tests/analyzer.test.mjs
```

---

## Security & Privacy Architecture

- **Read-Only Transcripts:** Never modifies workspace files or transcripts; only writes the plugin's own UI preferences locally outside the plugin install folder (`ANTIGRAVITY_EXECUTABLE_DATA_DIR/preferences.json` or `~/.gemini/config/session-pulse-preferences.json`) so updates preserve your settings.
- **Zero Outbound Network:** Only optional loopback RPC (`localhost` / `127.0.0.1` / `[::1]`) to `ConversationService/GetConversation` for conversation titles.
- **No Elevated Installers:** `install.ps1` and `install.sh` only copy plugin files into `~/.gemini/config/plugins/session-pulse/`.

---

## License

MIT License — see [LICENSE](./LICENSE).
