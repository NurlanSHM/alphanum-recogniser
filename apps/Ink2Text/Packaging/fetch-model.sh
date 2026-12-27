#!/usr/bin/env bash
set -euo pipefail

URL=""
SHA256=""
OUTPUT_DIR=""
TOKEN="${INK2TEXT_MODEL_TOKEN:-}"

die() {
    echo "error: $*" >&2
    exit 1
}

usage() {
    cat <<'EOF'
Usage: fetch-model.sh --url URL --sha256 HEX --output DIR

Downloads a release Core ML model archive (a ZIP containing exactly one
.mlpackage or .mlmodelc), verifies its SHA-256 checksum, and extracts it into
DIR. Prints the extracted model path on stdout; progress goes to stderr.

Options:
  --url URL         Model archive URL: https://, file://, or loopback http://
                    (127.0.0.1, localhost, or [::1] with optional port)
  --sha256 HEX      Expected 64-character hex SHA-256 of the archive
  --output DIR      Directory for the extracted model (created if missing)
  -h, --help        Show this help

Environment:
  INK2TEXT_MODEL_TOKEN  Optional bearer token for private artifact storage.
                        It must not contain quotes, backslashes, or whitespace.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --url|--sha256|--output)
            [[ $# -ge 2 ]] || die "option $1 requires a value"
            case "$1" in
                --url) URL="$2" ;;
                --sha256) SHA256="$2" ;;
                --output) OUTPUT_DIR="$2" ;;
            esac
            shift 2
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

[[ -n "${URL}" ]] || die "--url is required"
[[ -n "${SHA256}" ]] || die "--sha256 is required"
[[ -n "${OUTPUT_DIR}" ]] || die "--output is required"
[[ "${SHA256}" =~ ^[0-9A-Fa-f]{64}$ ]] \
    || die "--sha256 must be a 64-character hex SHA-256"
SHA256="$(printf '%s' "${SHA256}" | tr '[:upper:]' '[:lower:]')"

case "${URL}" in
    -*)
        die "--url must not start with '-'"
        ;;
esac
if [[ "${URL}" =~ [[:space:]] ]]; then
    die "--url must not contain whitespace"
fi
[[ "${URL}" == *"://"* ]] \
    || die "--url must use https://, file://, or loopback http://"
URL_SCHEME="$(printf '%s' "${URL%%://*}" | tr '[:upper:]' '[:lower:]')"
case "${URL_SCHEME}" in
    https|file)
        ;;
    http)
        URL_AUTHORITY="${URL#*://}"
        URL_AUTHORITY="${URL_AUTHORITY%%[/?#]*}"
        LOOPBACK_HTTP_AUTHORITY='^(127\.0\.0\.1|localhost|\[::1\])(:([1-9][0-9]{0,4}))?$'
        if [[ ! "${URL_AUTHORITY}" =~ ${LOOPBACK_HTTP_AUTHORITY} ]]; then
            die "--url loopback http:// must use 127.0.0.1, localhost, or [::1] (with an optional port)"
        fi
        URL_PORT="${BASH_REMATCH[3]:-}"
        if [[ -n "${URL_PORT}" ]] && (( 10#${URL_PORT} > 65535 )); then
            die "--url loopback http:// port must be between 1 and 65535"
        fi
        ;;
    *)
        die "--url must use https://, file://, or loopback http://"
        ;;
esac

case "${TOKEN}" in
    *\"*|*\\*|*[[:space:]]*)
        die "INK2TEXT_MODEL_TOKEN must not contain quotes, backslashes, or whitespace"
        ;;
esac
for tool in awk curl ditto find head mktemp shasum tr wc; do
    command -v "${tool}" >/dev/null 2>&1 || die "required tool not found: ${tool}"
done

TEMP_DIR=""
STAGE_DIR=""
cleanup() {
    if [[ -n "${TEMP_DIR}" ]]; then
        rm -rf -- "${TEMP_DIR}"
    fi
    if [[ -n "${STAGE_DIR}" ]]; then
        rm -rf -- "${STAGE_DIR}"
    fi
}
trap cleanup EXIT

mkdir -p -- "${OUTPUT_DIR}"
OUTPUT_DIR="$(cd -- "${OUTPUT_DIR}" && pwd)"
TEMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/ink2text-model-download.XXXXXX")"
TEMP_FILE="${TEMP_DIR}/model-archive"
STAGE_DIR="$(mktemp -d "${OUTPUT_DIR}/.model-stage.XXXXXX")"

echo "==> Downloading model archive" >&2
if [[ -n "${TOKEN}" ]]; then
    printf 'header = "Authorization: Bearer %s"\n' "${TOKEN}" \
        | curl --config - --fail --location --silent --show-error --retry 3 \
            --output "${TEMP_FILE}" -- "${URL}"
else
    curl --fail --location --silent --show-error --retry 3 \
        --output "${TEMP_FILE}" -- "${URL}"
fi

ACTUAL_SHA256="$(shasum -a 256 "${TEMP_FILE}" | awk '{print $1}')"
[[ "${ACTUAL_SHA256}" == "${SHA256}" ]] \
    || die "model archive SHA-256 mismatch: expected ${SHA256}, got ${ACTUAL_SHA256}"

echo "==> Extracting model archive" >&2
ditto -x -k "${TEMP_FILE}" "${STAGE_DIR}" >/dev/null
FIND_LIST="${TEMP_DIR}/models.txt"
find "${STAGE_DIR}" \
    -not -path '*/__MACOSX/*' \
    \( -name '*.mlpackage' -o -name '*.mlmodelc' \) -print > "${FIND_LIST}"
MODEL_COUNT="$(wc -l < "${FIND_LIST}" | tr -d ' ')"
[[ "${MODEL_COUNT}" == "1" ]] \
    || die "model archive must contain exactly one .mlpackage or .mlmodelc (found ${MODEL_COUNT})"
MODEL_PATH="$(head -n 1 "${FIND_LIST}")"

case "${MODEL_PATH}" in
    *.mlpackage)
        [[ -f "${MODEL_PATH}/Manifest.json" ]] \
            || die "Core ML package is missing Manifest.json: ${MODEL_PATH}"
        ;;
    *.mlmodelc)
        [[ -f "${MODEL_PATH}/coremldata.bin" ]] \
            || die "compiled Core ML model is missing coremldata.bin: ${MODEL_PATH}"
        ;;
    *)
        die "unsupported model path in archive: ${MODEL_PATH}"
        ;;
esac

DESTINATION="${OUTPUT_DIR}/$(basename "${MODEL_PATH}")"
rm -rf -- "${DESTINATION}"
mv -- "${MODEL_PATH}" "${DESTINATION}"
echo "${DESTINATION}"
