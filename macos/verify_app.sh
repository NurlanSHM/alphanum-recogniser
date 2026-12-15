#!/bin/bash
# Check a built CharNet Studio.app bundle.
#
# Usage:
#   ./macos/verify_app.sh ["path/to/CharNet Studio.app"]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP="${1:-$SCRIPT_DIR/build/CharNet Studio.app}"
CONTENTS="$APP/Contents"
LAUNCHER="$CONTENTS/MacOS/CharNetStudio"

fail() {
    printf 'error: %s\n' "$*" >&2
    exit 1
}

[ -d "$APP" ] || fail "app bundle not found: $APP"
[ -f "$CONTENTS/Info.plist" ] || fail "missing Info.plist"
[ -x "$LAUNCHER" ] || fail "missing executable: $LAUNCHER"

plutil -lint "$CONTENTS/Info.plist" >/dev/null || fail "Info.plist is invalid"

icon_name="$(plutil -extract CFBundleIconFile raw "$CONTENTS/Info.plist" 2>/dev/null || true)"
if [ -n "$icon_name" ]; then
    [ -f "$CONTENTS/Resources/$icon_name.icns" ] || \
        fail "missing icon: $CONTENTS/Resources/$icon_name.icns"
fi

codesign --verify --deep --strict "$APP" >/dev/null 2>&1 || \
    fail "code signature verification failed"

log_file="$(mktemp "${TMPDIR:-/tmp}/charnet-verify.XXXXXX")"
trap 'rm -f "$log_file"' EXIT

if ! CHARNET_LOG="$log_file" "$LAUNCHER" --help >/dev/null 2>&1; then
    printf '%s\n' '--- launcher log ---' >&2
    tail -20 "$log_file" >&2 || true
    fail "the bundled launcher could not run --help"
fi

printf 'Verified %s\n' "$APP"
