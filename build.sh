#!/usr/bin/env bash
# build.sh — Build the ScreenChat onedir binary via PyInstaller.
#
# Prerequisites:
#   pip install pyinstaller
#
# Output:
#   dist/ScreenChat/ScreenChat   (Linux / macOS)
#   dist/ScreenChat/ScreenChat.exe  (Windows)
#
# The resulting dist/ScreenChat/ folder can be copied to any machine.
# Users must still have Ollama installed and a backend running separately.

set -e

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

if [ -f "$PROJECT_DIR/.venv/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$PROJECT_DIR/.venv/bin/activate"
fi

echo "[build.sh] Checking pyinstaller..."
if ! command -v pyinstaller &> /dev/null; then
    echo "[build.sh] pyinstaller not found. Installing..."
    pip install pyinstaller
fi

echo "[build.sh] Cleaning previous build artefacts..."
rm -rf build/ dist/

echo "[build.sh] Running PyInstaller (onedir mode)..."
PYTHONPATH="$PROJECT_DIR" pyinstaller screen_chat.spec

echo ""
echo "[build.sh] Build complete."
echo "  Binary:  dist/ScreenChat/ScreenChat"
echo ""
echo "[build.sh] Smoke-test (requires backend already running):"
echo "  ./dist/ScreenChat/ScreenChat"
echo ""
echo "[build.sh] NOTE: models/ is NOT bundled. Set OLLAMA_MODELS before running:"
echo "  export OLLAMA_MODELS=/path/to/models"
echo "  ollama serve"
