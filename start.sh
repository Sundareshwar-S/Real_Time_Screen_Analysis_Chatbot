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

# Load env vars from .env (skip lines starting with # and blank lines).
if [ -f "$PROJECT_DIR/.env" ]; then
    # shellcheck disable=SC2046
    export $(grep -v '^\s*#' "$PROJECT_DIR/.env" | grep -v '^\s*$' | xargs)
fi

FASTAPI_HOST="${FASTAPI_HOST:-127.0.0.1}"
FASTAPI_PORT="${FASTAPI_PORT:-8000}"

# ---------------------------------------------------------------------------
# Start Ollama (skip if already running).
# ---------------------------------------------------------------------------
if curl -sf "http://localhost:11434/api/tags" > /dev/null 2>&1; then
    echo "[start.sh] Ollama already running — skipping ollama serve."
    OLLAMA_PID=""
else
    echo "[start.sh] Starting Ollama..."
    ollama serve &
    OLLAMA_PID=$!
    # Wait up to 10 s for Ollama to become ready.
    for i in $(seq 1 10); do
        sleep 1
        if curl -sf "http://localhost:11434/api/tags" > /dev/null 2>&1; then
            echo "[start.sh] Ollama ready."
            break
        fi
        echo "[start.sh] Waiting for Ollama... ($i/10)"
    done
fi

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
