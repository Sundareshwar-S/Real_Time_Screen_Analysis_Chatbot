"""QSystemTrayIcon system tray entry point and HotkeyBridge."""
from __future__ import annotations

from PyQt6.QtCore import QObject, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPixmap
from PyQt6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

from ui.overlay import ChatOverlay


class HotkeyBridge(QObject):
    """Thread-safe signal bridge between the `keyboard` thread and the Qt main thread.

    `keyboard` callbacks run on a background thread. Calling Qt widget methods
    directly from that thread is undefined behaviour. Emitting a pyqtSignal is
    safe across threads — Qt queues it to the receiver's thread automatically.
    """

    capture_triggered = pyqtSignal()


class TrayManager(QObject):
    """Wraps QSystemTrayIcon and routes user actions to the overlay."""

    def __init__(self, overlay: ChatOverlay, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._overlay = overlay

        self._tray = QSystemTrayIcon(self._make_icon(), self)
        self._tray.setToolTip("ScreenChat — right-click for menu")

        menu = QMenu()
        menu.addAction("Capture && Ask", overlay.trigger_capture)
        menu.addAction("Show / Hide", self._toggle)
        menu.addSeparator()
        menu.addAction("Quit", QApplication.quit)

        self._tray.setContextMenu(menu)
        self._tray.activated.connect(self._on_activated)
        self._tray.show()

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _toggle(self) -> None:
        if self._overlay.isVisible():
            self._overlay.hide()
        else:
            self._overlay.show()
            self._overlay.raise_()
            self._overlay.activateWindow()

    def _on_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason == QSystemTrayIcon.ActivationReason.DoubleClick:
            self._overlay.trigger_capture()

    @staticmethod
    def _make_icon() -> QIcon:
        """Generate a simple 32×32 icon programmatically (no asset file required)."""
        pix = QPixmap(32, 32)
        pix.fill(QColor(0, 0, 0, 0))  # transparent base
        painter = QPainter(pix)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        path = QPainterPath()
        path.addRoundedRect(2, 2, 28, 28, 6, 6)
        painter.fillPath(path, QColor(60, 100, 200))
        # Draw a small "S" letter hint
        painter.setPen(QColor(255, 255, 255))
        font = painter.font()
        font.setBold(True)
        font.setPixelSize(18)
        painter.setFont(font)
        painter.drawText(pix.rect(), Qt.AlignmentFlag.AlignCenter, "S")
        painter.end()
        return QIcon(pix)
