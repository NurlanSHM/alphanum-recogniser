#!/bin/bash
# Launcher used inside the generated CharNet Studio.app bundle.

set -u

APP_NAME="CharNet Studio"
BUNDLE_MACOS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESOURCES_DIR="$(cd "$BUNDLE_MACOS_DIR/../Resources" && pwd)"

LOG_DIR="$HOME/Library/Logs/$APP_NAME"
LOG_FILE="${CHARNET_LOG:-$LOG_DIR/$APP_NAME.log}"
if [ -z "${CHARNET_LOG:-}" ]; then
    mkdir -p "$LOG_DIR" 2>/dev/null || true
fi

project_root=""
if [ -n "${CHARNET_HOME:-}" ]; then
    project_root="$CHARNET_HOME"
elif [ -f "$RESOURCES_DIR/project-root" ]; then
    project_root="$(cat "$RESOURCES_DIR/project-root")"
fi

# Fallback for an app built inside <repo>/macos/build.
if [ -z "$project_root" ] || [ ! -f "$project_root/charnet_studio.py" ]; then
    candidate="$(cd "$BUNDLE_MACOS_DIR/../../../../.." 2>/dev/null && pwd || true)"
    if [ -n "$candidate" ] && [ -f "$candidate/charnet_studio.py" ]; then
        project_root="$candidate"
    fi
fi

if [ -z "$project_root" ] || [ ! -f "$project_root/charnet_studio.py" ]; then
    message="Could not find charnet_studio.py. Keep the app inside the project folder or set CHARNET_HOME."
    printf '%s\n' "$message" >&2
    osascript -e 'on run argv
        display alert (item 1 of argv) message (item 2 of argv)
    end run' -- "$APP_NAME" "$message" >/dev/null 2>&1 || true
    exit 1
fi

python_bin=""
candidates=()
if [ -n "${CHARNET_PYTHON:-}" ]; then
    candidates+=("$CHARNET_PYTHON")
fi
candidates+=("$project_root/.venv/bin/python")
if [ -f "$RESOURCES_DIR/python-path" ]; then
    resource_python="$(cat "$RESOURCES_DIR/python-path")"
    if [ -n "$resource_python" ]; then
        candidates+=("$resource_python")
    fi
fi
candidates+=(
    "/usr/local/bin/python3"
    "/opt/homebrew/bin/python3"
    "python3"
)

# Turn a bare command ("python3") into its absolute path. Testing
# [ -x "python3" ] checks for a file in the current directory, which made the
# launcher miss every PATH-only interpreter (pyenv, conda, framework builds).
resolve_executable() {
    case "$1" in
        */*) printf '%s' "$1" ;;
        *) command -v "$1" 2>/dev/null || true ;;
    esac
}

for candidate in "${candidates[@]}"; do
    resolved="$(resolve_executable "$candidate")"
    if [ -n "$resolved" ] && [ -x "$resolved" ] && \
        "$resolved" -c 'import tkinter, torch, torchvision, PIL' >/dev/null 2>&1; then
        python_bin="$resolved"
        break
    fi
done

if [ -z "$python_bin" ]; then
    message="No Python with Tkinter, PyTorch, torchvision and Pillow was found. Install the requirements or set CHARNET_PYTHON."
    printf '%s\n' "$message" >&2
    osascript -e 'on run argv
        display alert (item 1 of argv) message (item 2 of argv)
    end run' -- "$APP_NAME" "$message" >/dev/null 2>&1 || true
    exit 1
fi

cd "$project_root" || exit 1
export PYTHONUNBUFFERED=1

if [ -t 1 ]; then
    "$python_bin" "$project_root/charnet_studio.py" "$@"
    status=$?
else
    if [ -f "$LOG_FILE" ] && \
        [ "$(wc -c < "$LOG_FILE" | tr -d '[:space:]')" -gt 5242880 ]; then
        mv -f "$LOG_FILE" "$LOG_FILE.1" 2>/dev/null || true
    fi
    {
        printf '\n[%s] Launching with %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$python_bin"
        "$python_bin" "$project_root/charnet_studio.py" "$@"
    } >>"$LOG_FILE" 2>&1
    status=$?
fi

if [ "$status" -ne 0 ] && [ ! -t 1 ]; then
    osascript -e 'on run argv
        display alert (item 1 of argv) message (item 2 of argv)
    end run' -- "$APP_NAME" "The app exited with status $status. See $LOG_FILE." >/dev/null 2>&1 || true
fi

exit "$status"
