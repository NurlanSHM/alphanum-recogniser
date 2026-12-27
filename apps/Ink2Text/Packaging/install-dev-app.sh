#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

DEV_APP_DIR="${DEV_APP_DIR-${HOME}/Applications}"
DEV_APP_NAME="${DEV_APP_NAME-Ink2Text Dev}"
DEV_BUNDLE_ID="${DEV_BUNDLE_ID-com.ink2text.Ink2Text.Dev}"
BUILD_DIR="${BUILD_DIR-${APP_ROOT}/dist/dev}"
OPEN_AFTER_INSTALL=1

die() {
    echo "error: $*" >&2
    exit 1
}

usage() {
    cat <<'EOF'
Usage: install-dev-app.sh [--no-open]

Builds a debug Ink2Text.app with the local Core ML model, installs it as
~/Applications/Ink2Text Dev.app, and opens it. The debug app has a separate
bundle identifier, so it can coexist with a release build.

The build requires a local Core ML model (the repository root model,
INK2TEXT_COREML, or MODEL). Export one with:
  python -m ink2text.inknet.model --checkpoint inknet_byclass.pth --coreml inknet_byclass.mlpackage

Options:
  --no-open        Build and install without launching the app
  -h, --help       Show this help

Environment:
  DEV_APP_DIR      Destination folder (default: ~/Applications)
  DEV_APP_NAME     Installed app name without .app (default: Ink2Text Dev)
  DEV_BUNDLE_ID    Debug bundle identifier (default: com.ink2text.Ink2Text.Dev)
  BUILD_DIR        Intermediate app output (default: apps/Ink2Text/dist/dev)
  MODEL            Local .mlpackage/.mlmodelc path passed to package-app.sh
  INK2TEXT_COREML  Alternative explicit model path
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-open)
            OPEN_AFTER_INSTALL=0
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            die "unknown option: $1 (try --help)"
            ;;
    esac
done

[[ -n "${DEV_APP_DIR}" ]] || die "DEV_APP_DIR must not be empty"
[[ -n "${DEV_APP_NAME}" ]] || die "DEV_APP_NAME must not be empty"
[[ -n "${DEV_BUNDLE_ID}" ]] || die "DEV_BUNDLE_ID must not be empty"
[[ -n "${BUILD_DIR}" ]] || die "BUILD_DIR must not be empty"
case "${DEV_APP_NAME}" in
    */*) die "DEV_APP_NAME must not contain '/'" ;;
esac

echo "==> Building debug app in ${BUILD_DIR}"
"${SCRIPT_DIR}/package-app.sh" \
    --configuration debug \
    --bundle-id "${DEV_BUNDLE_ID}" \
    --output "${BUILD_DIR}"

BUILT_APP="${BUILD_DIR}/Ink2Text.app"

[[ -d "${BUILT_APP}" ]] || die "debug build did not produce ${BUILT_APP}"
mkdir -p -- "${DEV_APP_DIR}"
DEV_APP_DIR="$(cd -- "${DEV_APP_DIR}" && pwd)"
DESTINATION="${DEV_APP_DIR}/${DEV_APP_NAME}.app"

# Quit the previous installed copy before replacing it, so the new build is
# what opens next.
if [[ -d "${DESTINATION}" ]]; then
    pkill -f "${DESTINATION}/Contents/MacOS/Ink2Text" 2>/dev/null || true
fi

rm -rf "${DESTINATION}"
ditto "${BUILT_APP}" "${DESTINATION}"
plutil -replace CFBundleDisplayName -string "${DEV_APP_NAME}" \
    "${DESTINATION}/Contents/Info.plist"
plutil -replace CFBundleName -string "${DEV_APP_NAME}" \
    "${DESTINATION}/Contents/Info.plist"

# Editing Info.plist invalidates the package signature. Re-sign the nested
# resource bundle and the app ad hoc for local use.
codesign --force --sign - \
    "${DESTINATION}/Contents/Resources/Ink2Text_Ink2TextNative.bundle"
codesign --force --sign - "${DESTINATION}"
codesign --verify --deep --strict "${DESTINATION}"

echo "Installed: ${DESTINATION}"
if [[ "${OPEN_AFTER_INSTALL}" == "1" ]]; then
    open "${DESTINATION}"
fi
