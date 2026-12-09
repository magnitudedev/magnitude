#!/usr/bin/env bash

set -euo pipefail

TARGET="$HOME/.local/share/applications/magnitude-desktop.desktop"

echo "===== ROLLING BACK MAGNITUDE WAYLAND FIX ====="

if [ -f "$TARGET" ]; then
    rm -v "$TARGET"
fi

if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "$HOME/.local/share/applications"
fi

echo "Rollback completed."
echo "Quit and relaunch Magnitude to use the original launcher."
