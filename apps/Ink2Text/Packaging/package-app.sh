#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${APP_ROOT}/../.." && pwd)"

CONFIGURATION="${CONFIGURATION:-release}"
OUTPUT_DIR="${OUTPUT_DIR:-${APP_ROOT}/dist}"
MODEL_PATH="${INK2TEXT_COREML:-${MODEL:-}}"
BUNDLE_ID="${BUNDLE_ID:-com.ink2text.Ink2Text}"
BUILD_NUMBER="${BUILD_NUMBER:-}"
CODESIGN_IDENTITY="${CODESIGN_IDENTITY:--}"
NOTARY_PROFILE="${NOTARY_PROFILE:-}"
NOTARY_KEY="${NOTARY_KEY:-}"
NOTARY_KEY_ID="${NOTARY_KEY_ID:-}"
NOTARY_ISSUER="${NOTARY_ISSUER:-}"
ALLOW_MISSING_MODEL="${ALLOW_MISSING_MODEL:-0}"
SKIP_VERIFY="${SKIP_VERIFY:-0}"
MAKE_ZIP=0

die() {
    echo "error: $*" >&2
    exit 1
}

usage() {
    cat <<'EOF'
Usage: package-app.sh [options]

Builds a self-contained dist/Ink2Text.app with the SwiftUI executable,
bundled words.txt resource, app icon, Info.plist, and compiled Core ML model.

Options:
  --configuration NAME    Swift build configuration (default: release)
  --output DIR            Output directory (default: apps/Ink2Text/dist)
  --model PATH            .mlpackage, .mlmodelc, or directory containing one
                          (default: $INK2TEXT_COREML, else inknet_byclass in
                          the repository root)
  --bundle-id ID          CFBundleIdentifier (default: com.ink2text.Ink2Text)
  --build-number VALUE    CFBundleVersion (default: CFBundleShortVersionString)
  --sign IDENTITY         codesign identity; "-" is ad-hoc (default: "-")
  --notarize PROFILE      notarytool keychain profile; requires a Developer ID
                          signing identity and submits the zip before stapling
  --notary-key PATH       App Store Connect API key (.p8) for notarytool;
                          requires --notary-key-id and a Developer ID identity
  --notary-key-id ID      App Store Connect API key ID
  --notary-issuer ID      App Store Connect issuer ID (required for Team keys;
                          omit for Individual keys)
  --zip                   Also write Ink2Text-<version>.zip
  --allow-missing-model   Package without a Core ML model (development/layout
                          checks only; automatic recognition needs the bridge)
  --skip-verify           Skip running the packaged app's --self-check
  -h, --help              Show this help

Notarization uses either --notarize PROFILE / NOTARY_PROFILE or App Store
Connect API key auth (--notary-key, --notary-key-id, and optional
--notary-issuer), never both.

Environment:
  CONFIGURATION, OUTPUT_DIR, INK2TEXT_COREML, BUNDLE_ID, BUILD_NUMBER,
  CODESIGN_IDENTITY, NOTARY_PROFILE, NOTARY_KEY, NOTARY_KEY_ID, NOTARY_ISSUER,
  ALLOW_MISSING_MODEL, SKIP_VERIFY, MODEL, DEVELOPER_DIR
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --configuration|--output|--model|--bundle-id|--build-number|--sign|--notarize|--notary-key|--notary-key-id|--notary-issuer)
            [[ $# -ge 2 ]] || die "option $1 requires a value"
            [[ -n "$2" ]] || die "option $1 requires a non-empty value"
            case "$1" in
                --configuration) CONFIGURATION="$2" ;;
                --output) OUTPUT_DIR="$2" ;;
                --model) MODEL_PATH="$2" ;;
                --bundle-id) BUNDLE_ID="$2" ;;
                --build-number) BUILD_NUMBER="$2" ;;
                --sign) CODESIGN_IDENTITY="$2" ;;
                --notarize) NOTARY_PROFILE="$2" ;;
                --notary-key) NOTARY_KEY="$2" ;;
                --notary-key-id) NOTARY_KEY_ID="$2" ;;
                --notary-issuer) NOTARY_ISSUER="$2" ;;
            esac
            shift 2
            ;;
        --zip)
            MAKE_ZIP=1
            shift
            ;;
        --allow-missing-model)
            ALLOW_MISSING_MODEL=1
            shift
            ;;
        --skip-verify)
            SKIP_VERIFY=1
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

# SwiftUI's @State/@Environment macros need the Xcode toolchain, and
# coremlcompiler ships with Xcode rather than the Command Line Tools.
if [[ -z "${DEVELOPER_DIR:-}" || ! -x "${DEVELOPER_DIR}/usr/bin/xctest" ]]; then
    if [[ -x "/Applications/Xcode.app/Contents/Developer/usr/bin/xctest" ]]; then
        export DEVELOPER_DIR="/Applications/Xcode.app/Contents/Developer"
    fi
fi

VERSION_FILE="${APP_ROOT}/Sources/Ink2TextCore/Models/Version.swift"
VERSION="$(sed -n 's/.*semantic = "\([0-9][0-9.]*\)".*/\1/p' "${VERSION_FILE}" | head -n 1)"
DISPLAY_NAME="$(sed -n 's/.*displayName = "\([^"]*\)".*/\1/p' "${VERSION_FILE}" | head -n 1)"
[[ -n "${VERSION}" ]] || die "could not read Ink2TextVersion.semantic from ${VERSION_FILE}"
[[ -n "${DISPLAY_NAME}" ]] || die "could not read Ink2TextVersion.displayName from ${VERSION_FILE}"
[[ "${VERSION}" =~ ^[0-9]+(\.[0-9]+){1,2}$ ]] || die "invalid version: ${VERSION}"

PYTHON_VERSION="$(sed -n 's/^__version__ = "\([^"]*\)".*/\1/p' "${REPO_ROOT}/ink2text/version.py")"
PYTHON_DISPLAY_NAME="$(sed -n 's/^DISPLAY_NAME = "\([^"]*\)".*/\1/p' "${REPO_ROOT}/ink2text/version.py")"
[[ "${PYTHON_VERSION}" == "${VERSION}" ]] \
    || die "version mismatch: Version.swift is ${VERSION}, ink2text/version.py is ${PYTHON_VERSION:-missing}"
[[ "${PYTHON_DISPLAY_NAME}" == "${DISPLAY_NAME}" ]] \
    || die "display-name mismatch: Version.swift is '${DISPLAY_NAME}', ink2text/version.py is '${PYTHON_DISPLAY_NAME:-missing}'"
[[ -f "${SCRIPT_DIR}/AppIcon.icns" ]] || die "missing app icon: ${SCRIPT_DIR}/AppIcon.icns"
if [[ -z "${BUILD_NUMBER}" ]]; then
    BUILD_NUMBER="${VERSION}"
fi
[[ "${BUILD_NUMBER}" =~ ^[0-9]+(\.[0-9]+){0,2}$ ]] || die "invalid build number: ${BUILD_NUMBER}"
[[ "${BUNDLE_ID}" =~ ^[A-Za-z0-9.-]+$ ]] || die "invalid bundle identifier: ${BUNDLE_ID}"
[[ "${CONFIGURATION}" == "release" || "${CONFIGURATION}" == "debug" ]] \
    || die "configuration must be release or debug"

find_model_in_dir() {
    local directory="$1"
    local extension name
    for extension in mlpackage mlmodelc; do
        for name in inknet_byclass InkNet Ink2TextInkNet; do
            if [[ -e "${directory}/${name}.${extension}" ]]; then
                printf '%s\n' "${directory}/${name}.${extension}"
                return 0
            fi
        done
    done
    return 1
}

MODEL_SOURCE=""
if [[ -n "${MODEL_PATH}" ]]; then
    [[ -e "${MODEL_PATH}" ]] || die "Core ML model not found at ${MODEL_PATH}"
    case "${MODEL_PATH}" in
        *.mlpackage|*.mlmodelc)
            MODEL_SOURCE="${MODEL_PATH}"
            ;;
        *)
            if [[ -d "${MODEL_PATH}" ]]; then
                MODEL_SOURCE="$(find_model_in_dir "${MODEL_PATH}")" \
                    || die "no .mlpackage or .mlmodelc found in ${MODEL_PATH}"
            else
                die "unsupported Core ML model path: ${MODEL_PATH}"
            fi
            ;;
    esac
else
    MODEL_SOURCE="$(find_model_in_dir "${REPO_ROOT}" || true)"
fi

if [[ -n "${MODEL_SOURCE}" ]]; then
    case "${MODEL_SOURCE}" in
        *.mlpackage|*.mlmodelc) ;;
        *) die "unsupported Core ML model path: ${MODEL_SOURCE} (expected .mlpackage or .mlmodelc)" ;;
    esac
fi

if [[ -z "${MODEL_SOURCE}" && "${ALLOW_MISSING_MODEL}" != "1" ]]; then
    die "no Core ML model found. Export one first:
  python -m ink2text.inknet.model --checkpoint inknet_byclass.pth --coreml inknet_byclass.mlpackage
or pass --model PATH / INK2TEXT_COREML. Use --allow-missing-model only for layout checks."
fi

NOTARY_AUTH_MODE=0
if [[ -n "${NOTARY_PROFILE}" ]]; then
    NOTARY_AUTH_MODE=$((NOTARY_AUTH_MODE + 1))
fi
if [[ -n "${NOTARY_KEY}" || -n "${NOTARY_KEY_ID}" || -n "${NOTARY_ISSUER}" ]]; then
    NOTARY_AUTH_MODE=$((NOTARY_AUTH_MODE + 1))
    [[ -n "${NOTARY_KEY}" ]] \
        || die "App Store Connect API key auth requires --notary-key PATH (or NOTARY_KEY)"
    [[ -n "${NOTARY_KEY_ID}" ]] \
        || die "App Store Connect API key auth requires --notary-key-id ID (or NOTARY_KEY_ID)"
    [[ -f "${NOTARY_KEY}" ]] || die "App Store Connect API key not found: ${NOTARY_KEY}"
    [[ -r "${NOTARY_KEY}" ]] || die "App Store Connect API key is not readable: ${NOTARY_KEY}"
fi
if [[ "${NOTARY_AUTH_MODE}" -gt 1 ]]; then
    die "use either --notarize PROFILE / NOTARY_PROFILE or App Store Connect API key auth (--notary-key, --notary-key-id, optional --notary-issuer), not both"
fi
if [[ "${NOTARY_AUTH_MODE}" -eq 1 ]]; then
    [[ "${CODESIGN_IDENTITY}" != "-" && -n "${CODESIGN_IDENTITY}" ]] \
        || die "notarization requires a Developer ID signing identity (--sign / CODESIGN_IDENTITY)"
fi

echo "==> Building Ink2Text ${VERSION} (${CONFIGURATION})"
(cd "${APP_ROOT}" && swift build -c "${CONFIGURATION}" --product Ink2Text)
BIN_DIR="$(cd "${APP_ROOT}" && swift build -c "${CONFIGURATION}" --show-bin-path)"
EXECUTABLE="${BIN_DIR}/Ink2Text"
RESOURCE_SOURCE="${APP_ROOT}/Sources/Ink2TextNative/Resources/words.txt"
[[ -x "${EXECUTABLE}" ]] || die "missing built executable: ${EXECUTABLE}"
[[ -f "${RESOURCE_SOURCE}" ]] || die "missing bundled context words: ${RESOURCE_SOURCE}"

mkdir -p "${OUTPUT_DIR}"
OUTPUT_DIR="$(cd "${OUTPUT_DIR}" && pwd)"
APP="${OUTPUT_DIR}/Ink2Text.app"
RESOURCES="${APP}/Contents/Resources"
RESOURCE_BUNDLE_DEST="${RESOURCES}/Ink2Text_Ink2TextNative.bundle"
MODEL_DEST="${RESOURCES}/inknet_byclass.mlmodelc"

rm -rf "${APP}"
mkdir -p "${APP}/Contents/MacOS" "${RESOURCES}" "${RESOURCE_BUNDLE_DEST}/Contents/Resources"
install -m 755 "${EXECUTABLE}" "${APP}/Contents/MacOS/Ink2Text"
install -m 644 "${RESOURCE_SOURCE}" "${RESOURCE_BUNDLE_DEST}/Contents/Resources/words.txt"
# Build the resource bundle explicitly rather than copying SwiftPM's build
# output: older SwiftPM releases omit Info.plist, which makes codesign reject
# the nested bundle and can confuse Foundation bundle lookup.
cat > "${RESOURCE_BUNDLE_DEST}/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleIdentifier</key>
    <string>ink2text.Ink2TextNative.resources</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>Ink2Text_Ink2TextNative</string>
    <key>CFBundlePackageType</key>
    <string>BNDL</string>
    <key>CFBundleSupportedPlatforms</key>
    <array>
        <string>MacOSX</string>
    </array>
</dict>
</plist>
PLIST
plutil -lint "${RESOURCE_BUNDLE_DEST}/Contents/Info.plist" >/dev/null
ditto "${SCRIPT_DIR}/AppIcon.icns" "${RESOURCES}/AppIcon.icns"
printf 'APPL????' > "${APP}/Contents/PkgInfo"

if [[ -n "${MODEL_SOURCE}" ]]; then
    case "${MODEL_SOURCE}" in
        *.mlpackage)
            echo "==> Compiling $(basename "${MODEL_SOURCE}") with coremlcompiler"
            xcrun coremlcompiler compile "${MODEL_SOURCE}" "${RESOURCES}" \
                || die "coremlcompiler failed for ${MODEL_SOURCE}"
            COMPILED="${RESOURCES}/$(basename "${MODEL_SOURCE%.mlpackage}").mlmodelc"
            [[ -d "${COMPILED}" ]] || die "coremlcompiler did not produce ${COMPILED}"
            if [[ "${COMPILED}" != "${MODEL_DEST}" ]]; then
                rm -rf "${MODEL_DEST}"
                mv "${COMPILED}" "${MODEL_DEST}"
            fi
            ;;
        *.mlmodelc)
            echo "==> Copying compiled model $(basename "${MODEL_SOURCE}")"
            ditto "${MODEL_SOURCE}" "${MODEL_DEST}"
            ;;
    esac
    [[ -f "${MODEL_DEST}/coremldata.bin" ]] \
        || die "bundled Core ML model is incomplete: ${MODEL_DEST}"
    echo "==> Bundled Core ML model: ${MODEL_DEST}"
else
    echo "warning: packaging without a Core ML model; automatic recognition will fall back to the Python bridge" >&2
fi

sed -e "s|__VERSION__|${VERSION}|g" \
    -e "s|__BUILD_NUMBER__|${BUILD_NUMBER}|g" \
    -e "s|__BUNDLE_ID__|${BUNDLE_ID}|g" \
    -e "s|__DISPLAY_NAME__|${DISPLAY_NAME}|g" \
    "${SCRIPT_DIR}/Info.plist" > "${APP}/Contents/Info.plist"
plutil -lint "${APP}/Contents/Info.plist" >/dev/null

echo "==> Signing with identity: ${CODESIGN_IDENTITY}"
SIGN_ARGS=(--force --sign "${CODESIGN_IDENTITY}")
if [[ "${CODESIGN_IDENTITY}" != "-" ]]; then
    SIGN_ARGS+=(--options runtime --timestamp)
fi
codesign "${SIGN_ARGS[@]}" "${RESOURCE_BUNDLE_DEST}"
codesign "${SIGN_ARGS[@]}" "${APP}"
codesign --verify --deep --strict --verbose=2 "${APP}"

if [[ -n "${MODEL_SOURCE}" && "${SKIP_VERIFY}" != "1" ]]; then
    echo "==> Verifying packaged app with --self-check"
    VERIFY_DIR="$(mktemp -d "${TMPDIR:-/tmp}/ink2text-verify.XXXXXX")"
    trap 'rm -rf "${VERIFY_DIR}"' EXIT
    SELF_CHECK_OUTPUT="$(
        cd "${VERIFY_DIR}" && \
        env -i HOME="${HOME}" PATH="/usr/bin:/bin" TMPDIR="${TMPDIR:-/tmp}" \
            "${APP}/Contents/MacOS/Ink2Text" --self-check
    )"
    printf '%s\n' "${SELF_CHECK_OUTPUT}"
    printf '%s\n' "${SELF_CHECK_OUTPUT}" \
        | grep -F "/Ink2Text.app/Contents/Resources/inknet_byclass.mlmodelc" >/dev/null \
        || die "self-check did not load the bundled Core ML model"
    printf '%s\n' "${SELF_CHECK_OUTPUT}" | grep -F "status: ok" >/dev/null \
        || die "self-check did not report ok"
    rm -rf "${VERIFY_DIR}"
    trap - EXIT
fi

ZIP=""
if [[ "${MAKE_ZIP}" == "1" || "${NOTARY_AUTH_MODE}" -eq 1 ]]; then
    ZIP="${OUTPUT_DIR}/Ink2Text-${VERSION}.zip"
    rm -f "${ZIP}"
    ditto -c -k --sequesterRsrc --keepParent "${APP}" "${ZIP}"
fi

if [[ "${NOTARY_AUTH_MODE}" -eq 1 ]]; then
    echo "==> Submitting archive to Apple notary service"
    NOTARY_ARGS=()
    if [[ -n "${NOTARY_PROFILE}" ]]; then
        NOTARY_ARGS+=(--keychain-profile "${NOTARY_PROFILE}")
    else
        NOTARY_ARGS+=(--key "${NOTARY_KEY}" --key-id "${NOTARY_KEY_ID}")
        if [[ -n "${NOTARY_ISSUER}" ]]; then
            NOTARY_ARGS+=(--issuer "${NOTARY_ISSUER}")
        fi
    fi
    xcrun notarytool submit "${NOTARY_ARGS[@]}" --wait "${ZIP}"
    xcrun stapler staple "${APP}"
    xcrun stapler validate "${APP}"
    spctl --assess --type execute --verbose=2 "${APP}"
    rm -f "${ZIP}"
    ditto -c -k --sequesterRsrc --keepParent "${APP}" "${ZIP}"
fi

echo "Packaged: ${APP}"
if [[ -n "${ZIP}" ]]; then
    echo "Archive: ${ZIP}"
fi
