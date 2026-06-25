#!/usr/bin/env bash
# start.sh — Boot Ollama + FastAPI backend + PyQt6 overlay in one command.
#
# Linux global hotkey (Ctrl+Shift+V) requires /dev/input access.
# Run with:  sudo ./start.sh   to enable global hotkey (UI still runs as your user).
# Tray menu "Capture & Ask" works without sudo.

set -e

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

# Activate virtualenv if present.
if [ -f "$PROJECT_DIR/.venv/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$PROJECT_DIR/.venv/bin/activate"
fi

# Make all project modules importable regardless of cwd.
export PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}"

# Point Ollama at the project-local model store (portability).
export OLLAMA_MODELS="$PROJECT_DIR/models"

# Reduce memory use and speed up long-context vision inference when supported.
export OLLAMA_FLASH_ATTENTION="${OLLAMA_FLASH_ATTENTION:-1}"

# Load env vars from .env (skip lines starting with # and blank lines).
if [ -f "$PROJECT_DIR/.env" ]; then
    # shellcheck disable=SC2046
    export $(grep -v '^\s*#' "$PROJECT_DIR/.env" | grep -v '^\s*$' | xargs)
fi

# Resolve relative OLLAMA_MODELS against project root (ollama serve runs from $HOME).
case "${OLLAMA_MODELS:-}" in
    ""|./models|models) OLLAMA_MODELS="$PROJECT_DIR/models" ;;
    ./*) OLLAMA_MODELS="$PROJECT_DIR/${OLLAMA_MODELS#./}" ;;
    /*) ;; # already absolute — keep as-is
    *) OLLAMA_MODELS="$PROJECT_DIR/$OLLAMA_MODELS" ;;
esac
export OLLAMA_MODELS
mkdir -p "$OLLAMA_MODELS"

FASTAPI_HOST="${FASTAPI_HOST:-127.0.0.1}"
FASTAPI_PORT="${FASTAPI_PORT:-8000}"
OLLAMA_BASE_URL="${OLLAMA_BASE_URL:-http://localhost:11434}"
OLLAMA_HOST="${OLLAMA_HOST:-${OLLAMA_BASE_URL#http://}}"
OLLAMA_HOST="${OLLAMA_HOST#https://}"

# ---------------------------------------------------------------------------
# Start Ollama (restart if unhealthy — stale cwd on external HDD breaks inference).
# ---------------------------------------------------------------------------
_ollama_model="${OLLAMA_MODEL:-llama3.2-vision:11b}"

_ollama_tags_reachable() {
    curl -sf "${OLLAMA_BASE_URL}/api/tags" > /dev/null 2>&1
}

_ollama_model_present() {
    curl -sf "${OLLAMA_BASE_URL}/api/tags" 2>/dev/null | python3 -c "
import json, sys
model = sys.argv[1]
try:
    data = json.load(sys.stdin)
except Exception:
    sys.exit(1)
models = data.get('models') or []
names = {m.get('name', '') for m in models}
base = model.split(':')[0]
ok = (
    model in names
    or base in {n.split(':')[0] for n in names}
    or any(n.startswith(f'{base}:') for n in names)
)
sys.exit(0 if ok else 1)
" "$_ollama_model"
}

_ollama_chat_ok() {
    curl -sf -X POST "${OLLAMA_BASE_URL}/api/chat" \
        -H "Content-Type: application/json" \
        -d "{\"model\":\"${_ollama_model}\",\"messages\":[{\"role\":\"user\",\"content\":\"ping\"}],\"stream\":false,\"options\":{\"num_predict\":1}}" \
        > /dev/null 2>&1
}

_kill_ollama_on_port() {
    local pid
    pid="$(ss -tlnp 2>/dev/null | grep "127.0.0.1:${OLLAMA_HOST##*:}" | sed -n 's/.*pid=\([0-9]*\).*/\1/p' | head -1)"
    if [ -n "$pid" ]; then
        echo "[start.sh] Stopping stale Ollama (pid ${pid}) on ${OLLAMA_HOST}..."
        kill "$pid" 2>/dev/null || true
        sleep 1
    fi
}

_ollama_wait_up() {
    local i
    for i in $(seq 1 30); do
        if _ollama_tags_reachable; then
            return 0
        fi
        sleep 1
        if [ "$((i % 5))" -eq 0 ]; then
            echo "[start.sh] Waiting for Ollama server... ($i/30)"
        fi
    done
    echo "[start.sh] ERROR: Ollama not reachable at ${OLLAMA_BASE_URL} after 30s."
    echo "[start.sh] Check that ollama is installed and port ${OLLAMA_HOST##*:} is free."
    return 1
}

_ollama_ensure_model() {
    if _ollama_model_present; then
        echo "[start.sh] Model ${_ollama_model} found in ${OLLAMA_MODELS}."
        return 0
    fi
    echo "[start.sh] Model ${_ollama_model} not in store — pulling into ${OLLAMA_MODELS} (one-time download)..."
    if ! OLLAMA_MODELS="$OLLAMA_MODELS" OLLAMA_HOST="$OLLAMA_HOST" ollama pull "$_ollama_model"; then
        echo "[start.sh] ERROR: Failed to pull ${_ollama_model} into ${OLLAMA_MODELS}."
        echo "[start.sh] Check your network connection or run manually:"
        echo "  OLLAMA_MODELS=\"${OLLAMA_MODELS}\" OLLAMA_HOST=\"${OLLAMA_HOST}\" ollama pull ${_ollama_model}"
        return 1
    fi
    if ! _ollama_model_present; then
        echo "[start.sh] ERROR: Pull finished but ${_ollama_model} is still missing from /api/tags."
        echo "[start.sh] Model store: ${OLLAMA_MODELS}"
        return 1
    fi
    echo "[start.sh] Model ${_ollama_model} ready in ${OLLAMA_MODELS}."
    return 0
}

if _ollama_tags_reachable && _ollama_model_present && _ollama_chat_ok; then
    echo "[start.sh] Ollama healthy at ${OLLAMA_BASE_URL} — skipping ollama serve."
    OLLAMA_PID=""
else
    if _ollama_tags_reachable; then
        echo "[start.sh] Ollama reachable but model/chat not ready — restarting (store: ${OLLAMA_MODELS})."
        _kill_ollama_on_port
    fi
    # Start from $HOME so llama-server never inherits a stale external-drive cwd.
    echo "[start.sh] Starting Ollama (models: ${OLLAMA_MODELS}, host: ${OLLAMA_HOST}, cwd: ${HOME:-/tmp})..."
    (
        cd "${HOME:-/tmp}"
        OLLAMA_MODELS="$OLLAMA_MODELS" OLLAMA_HOST="$OLLAMA_HOST" ollama serve
    ) &
    OLLAMA_PID=$!
    _ollama_wait_up || exit 1
    _ollama_ensure_model || exit 1
    if ! _ollama_chat_ok; then
        echo "[start.sh] ERROR: Model ${_ollama_model} is present but chat probe failed on ${OLLAMA_BASE_URL}."
        echo "[start.sh] Try restarting Ollama or check GPU/RAM availability."
        exit 1
    fi
    echo "[start.sh] Ollama ready at ${OLLAMA_BASE_URL}."
fi

# Warm-up: load model weights into RAM and keep loaded for the session.
echo "[start.sh] Warming up model ${_ollama_model}..."
curl -sf -X POST "${OLLAMA_BASE_URL}/api/chat" \
    -H "Content-Type: application/json" \
    -d "{\"model\":\"${_ollama_model}\",\"messages\":[{\"role\":\"user\",\"content\":\"ping\"}],\"stream\":false,\"keep_alive\":-1,\"options\":{\"num_predict\":1}}" \
    > /dev/null 2>&1 \
    && echo "[start.sh] Model warm-up complete (keep_alive=-1)." \
    || echo "[start.sh] Warning: model warm-up failed — first chat may be slow."

# ---------------------------------------------------------------------------
# Start FastAPI backend (skip if already running on the configured port).
# ---------------------------------------------------------------------------
HEALTH_URL="http://${FASTAPI_HOST}:${FASTAPI_PORT}/health"

if curl -sf "$HEALTH_URL" > /dev/null 2>&1; then
    echo "[start.sh] Backend already running at $HEALTH_URL — skipping uvicorn."
    UVICORN_PID=""
else
    echo "[start.sh] Starting FastAPI backend..."
    uvicorn backend.main:app \
        --host "$FASTAPI_HOST" \
        --port "$FASTAPI_PORT" &
    UVICORN_PID=$!

    # Wait up to 30 s for the backend's /health endpoint to respond.
    echo "[start.sh] Waiting for backend health check..."
    for i in $(seq 1 30); do
        sleep 1
        if curl -sf "$HEALTH_URL" > /dev/null 2>&1; then
            echo "[start.sh] Backend ready at $HEALTH_URL"
            break
        fi
        echo "[start.sh] Waiting for backend... ($i/30)"
    done
fi

# ---------------------------------------------------------------------------
# Cleanup trap — kill background processes on exit.
# ---------------------------------------------------------------------------
cleanup() {
    echo "[start.sh] Shutting down..."
    [ -n "$UVICORN_PID" ] && kill "$UVICORN_PID" 2>/dev/null || true
    [ -n "$OLLAMA_PID"  ] && kill "$OLLAMA_PID"  2>/dev/null || true
}
trap cleanup INT TERM EXIT

# When started via sudo, read the real session env from the user's live /proc environment.
# Root can read /proc/<pid>/environ; a fresh printenv subprocess cannot see session DBus vars.
if [ "$(id -u)" -eq 0 ] && [ -n "${SUDO_USER:-}" ]; then
    _USER_PID=$(pgrep -u "$SUDO_USER" -n 2>/dev/null || true)
    if [ -n "$_USER_PID" ]; then
        for _var in DISPLAY WAYLAND_DISPLAY XAUTHORITY DBUS_SESSION_BUS_ADDRESS XDG_RUNTIME_DIR; do
            _val=$(tr '\0' '\n' < /proc/"$_USER_PID"/environ 2>/dev/null \
                   | grep "^${_var}=" | head -1 | cut -d= -f2-)
            if [ -n "$_val" ]; then
                export "${_var}=${_val}"
            fi
        done
    fi
    # Derive XDG_RUNTIME_DIR from uid as a reliable fallback.
    if [ -z "${XDG_RUNTIME_DIR:-}" ]; then
        _USER_UID=$(id -u "$SUDO_USER" 2>/dev/null || true)
        [ -n "$_USER_UID" ] && export XDG_RUNTIME_DIR="/run/user/$_USER_UID"
    fi
    echo "[start.sh] Inherited display env from user: $SUDO_USER (DISPLAY=${DISPLAY:-unset}, WAYLAND=${WAYLAND_DISPLAY:-unset})"
fi

# ---------------------------------------------------------------------------
# Launch PyQt6 overlay (foreground — blocks until the window process exits).
# ---------------------------------------------------------------------------
if [ "$(id -u)" -eq 0 ]; then
    echo "[start.sh] Running as root — global hotkey Ctrl+Shift+V will be active."
else
    echo "[start.sh] Running without root — global hotkey unavailable."
    echo "[start.sh] Use tray menu 'Capture & Ask', or re-run with: sudo ./start.sh"
fi

# Run the UI as the desktop user when invoked via sudo (portal/Qt need session DBus).
if [ "$(id -u)" -eq 0 ] && [ -n "${SUDO_USER:-}" ]; then
    sudo -u "$SUDO_USER" \
        DISPLAY="${DISPLAY:-}" \
        WAYLAND_DISPLAY="${WAYLAND_DISPLAY:-}" \
        XAUTHORITY="${XAUTHORITY:-}" \
        DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-}" \
        XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-}" \
        PYTHONPATH="$PYTHONPATH" \
        OLLAMA_MODELS="$OLLAMA_MODELS" \
        PATH="$PATH" \
        "$PROJECT_DIR/.venv/bin/python" -m ui.main
else
    python -m ui.main
fi
