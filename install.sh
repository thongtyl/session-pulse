#!/usr/bin/env bash
set -euo pipefail

SRC_DIR="$(cd "$(dirname "$0")" && pwd)"
DST_DIR="${HOME}/.gemini/config/plugins/session-pulse"

mkdir -p "$DST_DIR"
cp -f "$SRC_DIR/plugin.json" "$DST_DIR/plugin.json"
cp -Rf "$SRC_DIR/assets" "$DST_DIR/"
cp -Rf "$SRC_DIR/sidecars" "$DST_DIR/"
cp -Rf "$SRC_DIR/skills" "$DST_DIR/"

echo "Installed Session Pulse to: $DST_DIR"
echo "Next: Restart Antigravity App (or toggle Session Pulse in Customizations -> Installed)."
