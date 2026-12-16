#!/bin/bash
# Build a local macOS .app bundle for CharNet Studio.
#
# The bundle is a lightweight launcher: it points at this checkout and at a
# Python interpreter that has Tkinter and PyTorch. It is not a standalone
# distribution yet; that can be added later with PyInstaller or py2app.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

APP_NAME="CharNet Studio"
BUILD_DIR="$SCRIPT_DIR/build"
APP_DIR="$BUILD_DIR/$APP_NAME.app"
CONTENTS_DIR="$APP_DIR/Contents"
MACOS_DIR="$CONTENTS_DIR/MacOS"
RESOURCES_DIR="$CONTENTS_DIR/Resources"

python_bin=""
for candidate in \
    "${CHARNET_PYTHON:-}" \
    "$PROJECT_ROOT/.venv/bin/python" \
    "/usr/local/bin/python3" \
    "/opt/homebrew/bin/python3" \
    "$(command -v python3 || true)"; do
    if [ -n "$candidate" ] && [ -x "$candidate" ] && \
        "$candidate" -c 'import tkinter, torch, torchvision, PIL' >/dev/null 2>&1; then
        python_bin="$candidate"
        break
    fi
done

if [ -z "$python_bin" ]; then
    cat >&2 <<'EOF'
No Python with Tkinter and PyTorch was found.

Install the project requirements, or set CHARNET_PYTHON to a suitable
interpreter before running this script.
EOF
    exit 1
fi

rm -rf "$APP_DIR"
mkdir -p "$MACOS_DIR" "$RESOURCES_DIR"

cp "$SCRIPT_DIR/Info.plist" "$CONTENTS_DIR/Info.plist"
cp "$SCRIPT_DIR/launcher.sh" "$MACOS_DIR/CharNetStudio"
chmod +x "$MACOS_DIR/CharNetStudio"

printf '%s\n' "$PROJECT_ROOT" > "$RESOURCES_DIR/project-root"
printf '%s\n' "$python_bin" > "$RESOURCES_DIR/python-path"

ICON_SOURCE="${CHARNET_ICON:-$SCRIPT_DIR/AppIcon.icns}"
if [ -f "$ICON_SOURCE" ]; then
    cp "$ICON_SOURCE" "$RESOURCES_DIR/AppIcon.icns"
elif "$python_bin" "$SCRIPT_DIR/make_icon.py" "$RESOURCES_DIR/AppIcon.icns"; then
    :
else
    printf 'warning: no app icon was generated; the bundle will use the default icon\n' >&2
fi

plutil -lint "$CONTENTS_DIR/Info.plist" >/dev/null

# Ad-hoc signing keeps local Gatekeeper checks quiet. Failures are non-fatal.
if command -v codesign >/dev/null 2>&1; then
    codesign --force --deep --sign - "$APP_DIR" >/dev/null 2>&1 || true
fi

printf 'Built %s\n' "$APP_DIR"
printf 'Open with: open "%s"\n' "$APP_DIR"
