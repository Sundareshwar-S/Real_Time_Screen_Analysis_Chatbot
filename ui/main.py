"""Entry point. Launches the ChatOverlay desktop application."""
from __future__ import annotations

import logging
import sys

import httpx
from PyQt6.QtWidgets import QApplication, QMessageBox

from ui.config import HEALTH_URL
from ui.overlay import ChatOverlay
from ui.tray import HotkeyBridge, TrayManager

logger = logging.getLogger(__name__)


def _check_backend() -> str | None:
    """GET /health and return a human-readable error string, or None if healthy."""
    try:
        resp = httpx.get(HEALTH_URL, timeout=3.0)
        data = resp.json()
        if data.get("ollama") != "reachable":
            return (
                "Ollama is not reachable.\n\n"
                "Fix: open a terminal and run:\n"
                "  export OLLAMA_MODELS=$(pwd)/models\n"
                "  ollama serve"
            )
        return None
    except httpx.ConnectError:
        return (
            "Cannot reach the FastAPI backend.\n\n"
            "Fix: open a terminal and run:\n"
            "  uvicorn backend.main:app --host 127.0.0.1 --port 8000"
        )
    except Exception as exc:
        return f"Health check failed: {exc}"


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    app = QApplication(sys.argv)
    app.setApplicationName("ScreenChat")
    # Keep the process alive when the overlay window is hidden.
    app.setQuitOnLastWindowClosed(False)

    err = _check_backend()
    if err:
        QMessageBox.warning(
            None,
            "ScreenChat — Backend Warning",
            f"{err}\n\nThe app will still launch. Fix the issue, then use "
            "'Capture & Ask' from the tray menu.",
        )

    overlay = ChatOverlay()

    # HotkeyBridge lives in the main thread; its signal is queued automatically
    # when emitted from the keyboard library's background thread.
    bridge = HotkeyBridge()
    bridge.capture_triggered.connect(overlay.trigger_capture)

    tray = TrayManager(overlay)  # kept alive via parent QApplication scope

    try:
        import keyboard  # type: ignore[import]
        keyboard.add_hotkey("ctrl+shift+v", bridge.capture_triggered.emit)
        logger.info("Global hotkey Ctrl+Shift+V registered successfully.")
    except Exception as exc:
        logger.warning(
            "Global hotkey registration failed: %s. "
            "On Linux this usually requires root — try: sudo ./start.sh. "
            "Tray menu 'Capture & Ask' works without sudo.",
            exc,
        )

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
