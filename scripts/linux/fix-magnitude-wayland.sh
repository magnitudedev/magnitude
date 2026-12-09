#!/usr/bin/env bash

set -euo pipefail

echo "=========================================="
echo " Magnitude Wayland Compatibility Fix"
echo "=========================================="

SOURCE="/usr/share/applications/magnitude-desktop.desktop"
APPDIR="$HOME/.local/share/applications"
TARGET="$APPDIR/magnitude-desktop.desktop"

if ! command -v magnitude-desktop >/dev/null 2>&1; then
    echo "ERROR: Magnitude Desktop is not installed."
    exit 1
fi

if [ ! -f "$SOURCE" ]; then
    echo "ERROR: Original Magnitude launcher not found."
    exit 1
fi

mkdir -p "$APPDIR"

if [ -f "$TARGET" ]; then
    BACKUP="$TARGET.backup.$(date +%Y%m%d-%H%M%S)"
    cp -a "$TARGET" "$BACKUP"
    echo "Backup created: $BACKUP"
fi

cp "$SOURCE" "$TARGET"

sed -i \
's|^Exec=.*|Exec=magnitude-desktop --ozone-platform=wayland --disable-features=Vulkan,VulkanFromANGLE,DefaultANGLEVulkan --disable-vulkan|' \
"$TARGET"

chmod 644 "$TARGET"

if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "$APPDIR"
fi

echo
echo "===== UPDATED LAUNCHER ====="
grep -E '^(Name|Exec|Icon)=' "$TARGET"

echo
echo "Magnitude Wayland compatibility workaround installed."
echo "Quit Magnitude completely, then launch it from the desktop icon."
