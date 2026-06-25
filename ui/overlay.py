"""PyQt6 frameless always-on-top chat overlay. Hotkey: Ctrl+Shift+V."""
from __future__ import annotations

import base64
import logging
from typing import Optional

import httpx
from PyQt6.QtCore import (
    QObject,
    QPoint,
    QSize,
    QThread,
    Qt,
    QTimer,
    pyqtSignal,
    pyqtSlot,
)
from PyQt6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from capture.engine import ScreenCapture, is_mostly_black
from ui.config import CHAT_URL, OLLAMA_MODEL
from ui.crop import CropDialog
from ui.vision import should_send_image

logger = logging.getLogger(__name__)

_GRIP_SIZE = 16
_TITLE_BAR_HEIGHT = 30

_STYLE = """
QWidget#panel {
    background-color: rgba(28, 28, 30, 235);
    border-radius: 12px;
}
QTextEdit {
    background-color: rgba(18, 18, 20, 200);
    color: #E8E8E8;
    border: 1px solid rgba(80, 80, 85, 180);
    border-radius: 6px;
    font-size: 15px;
    padding: 6px;
}
QLineEdit {
    background-color: rgba(48, 48, 52, 220);
    color: #E8E8E8;
    border: 1px solid rgba(80, 80, 85, 180);
    border-radius: 6px;
    font-size: 15px;
    padding: 6px 10px;
}
QLineEdit:focus {
    border-color: rgba(100, 150, 255, 200);
}
QLabel#title {
    color: #AAAAAA;
    font-size: 12px;
    font-weight: bold;
    letter-spacing: 1px;
}
QLabel#status {
    color: #888888;
    font-size: 13px;
}
QLabel#resize_grip {
    color: #555555;
    font-size: 11px;
    padding: 0 2px 2px 0;
}
QPushButton#close_btn {
    background: transparent;
    color: #888888;
    border: none;
    font-size: 15px;
}
QPushButton#close_btn:hover {
    color: #FF6060;
}
QPushButton#send_btn {
    background-color: rgba(60, 100, 200, 220);
    color: #FFFFFF;
    border: none;
    border-radius: 6px;
    font-size: 15px;
    padding: 6px 16px;
    min-width: 60px;
}
QPushButton#send_btn:hover {
    background-color: rgba(80, 120, 230, 240);
}
QPushButton#send_btn:disabled {
    background-color: rgba(50, 50, 55, 180);
    color: #666666;
}
"""


class LoadingSpinner(QWidget):
    """Small rotating arc spinner shown while waiting for LLM tokens."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("loading_spinner")
        self.setFixedSize(18, 18)
        self._angle = 0
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._tick)

    def start(self) -> None:
        self._angle = 0
        self._timer.start()
        self.show()

    def stop(self) -> None:
        self._timer.stop()
        self.hide()

    def _tick(self) -> None:
        self._angle = (self._angle + 12) % 360
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(QColor(100, 150, 255, 220))
        pen.setWidth(2)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        margin = 3
        rect = self.rect().adjusted(margin, margin, -margin, -margin)
        painter.drawArc(rect, self._angle * 16, 270 * 16)
        painter.end()


class _StreamWorker(QObject):
    """Runs sync httpx streaming in a worker thread; emits tokens to the main thread."""

    token_received = pyqtSignal(str)
    error_occurred = pyqtSignal(str)
    finished_ok = pyqtSignal()

    def __init__(self, user_text: str, image_b64: Optional[str]) -> None:
        super().__init__()
        self.user_text = user_text
        self.image_b64 = image_b64

    @pyqtSlot()
    def run(self) -> None:
        payload: dict = {"user_text": self.user_text}
        if self.image_b64:
            payload["image_b64"] = self.image_b64
        try:
            with httpx.Client(timeout=None) as client:
                with client.stream("POST", CHAT_URL, json=payload) as resp:
                    if resp.status_code == 503:
                        try:
                            detail = resp.json().get("detail", "Ollama not ready")
                        except Exception:
                            detail = f"Ollama not ready — run `ollama pull {OLLAMA_MODEL}`"
                        self.error_occurred.emit(detail)
                        return
                    resp.raise_for_status()
                    for chunk in resp.iter_text():
                        if chunk:
                            self.token_received.emit(chunk)
            self.finished_ok.emit()
        except httpx.ConnectError:
            self.error_occurred.emit(
                "Cannot reach backend — is `uvicorn` running on port 8000?"
            )
        except Exception as exc:
            logger.error("Stream error: %s", exc)
            self.error_occurred.emit(f"Error: {exc}")


class ChatOverlay(QWidget):
    """Frameless, always-on-top, semi-transparent chat overlay."""

    def __init__(self) -> None:
        super().__init__()
        self._drag_pos: Optional[QPoint] = None
        self._resize_mode = False
        self._resize_origin: Optional[QPoint] = None
        self._resize_start_size: Optional[QSize] = None
        self.current_b64: Optional[str] = None
        self._image_sent_for_capture: bool = False
        self._thread: Optional[QThread] = None
        self._worker: Optional[_StreamWorker] = None
        self._received_token = False
        self._thinking_elapsed = 0
        self._thinking_timer = QTimer(self)
        self._thinking_timer.setInterval(1000)
        self._thinking_timer.timeout.connect(self._tick_thinking_timer)
        self._setup_window()
        self._build_ui()
        self._position_top_center()

    def trigger_capture(self) -> None:
        """Hide overlay, flush events, wait 150ms for repaint, then capture real screen."""
        self.hide()
        QApplication.processEvents()
        QTimer.singleShot(150, self._do_capture)

    def _do_capture(self) -> None:
        """Capture screen, optional crop, update thumbnail, show overlay, focus input."""
        try:
            capture = ScreenCapture()
            pil_img = self._capture_pil(capture)
            crop_result = CropDialog(pil_img).run()
            if crop_result.cancelled:
                self.current_b64 = None
                self._image_sent_for_capture = False
                self.screenshot_label.clear()
                self.screenshot_label.hide()
                self.status_label.setText("Capture cancelled")
            else:
                self.current_b64 = capture.encode_image(crop_result.pil)
                self._image_sent_for_capture = False
                if crop_result.cropped:
                    capture_status = "Cropped region captured — ask your question"
                else:
                    capture_status = "Full screen captured — ask your question"
                if not self._update_thumbnail(self.current_b64):
                    self.status_label.setText(
                        f"{capture_status} (preview failed to load)"
                    )
                else:
                    self.screenshot_label.show()
                    self.status_label.setText(capture_status)
        except Exception as exc:
            logger.error("Capture failed: %s", exc)
            self.status_label.setText(f"Capture failed: {exc}")
            self.current_b64 = None
            self._image_sent_for_capture = False
            self.screenshot_label.clear()
            self.screenshot_label.hide()
        self.show()
        self.raise_()
        self.activateWindow()
        self.input_box.setFocus()

    def _setup_window(self) -> None:
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setMinimumSize(420, 360)
        self.resize(580, 520)
        self.setMouseTracking(True)

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(0)

        panel = QWidget()
        panel.setObjectName("panel")
        self.setStyleSheet(_STYLE)

        inner = QVBoxLayout(panel)
        inner.setContentsMargins(14, 10, 14, 14)
        inner.setSpacing(8)

        title_row = QHBoxLayout()
        title_row.setContentsMargins(0, 0, 0, 0)
        title_lbl = QLabel("SCREENCHAT")
        title_lbl.setObjectName("title")
        close_btn = QPushButton("✕")
        close_btn.setObjectName("close_btn")
        close_btn.setFixedSize(22, 22)
        close_btn.clicked.connect(self.hide)
        close_btn.setToolTip("Hide (app stays in tray)")
        title_row.addWidget(title_lbl)
        title_row.addStretch()
        title_row.addWidget(close_btn)
        inner.addLayout(title_row)

        self.screenshot_label = QLabel()
        self.screenshot_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.screenshot_label.setMaximumHeight(150)
        self.screenshot_label.setMinimumHeight(80)
        self.screenshot_label.hide()
        inner.addWidget(self.screenshot_label)

        status_row = QHBoxLayout()
        status_row.setSpacing(6)
        self.loading_spinner = LoadingSpinner()
        self.loading_spinner.hide()
        status_row.addWidget(self.loading_spinner, alignment=Qt.AlignmentFlag.AlignTop)
        self.status_label = QLabel("Press Ctrl+Shift+V or use tray menu to capture")
        self.status_label.setObjectName("status")
        self.status_label.setWordWrap(True)
        status_row.addWidget(self.status_label, stretch=1)
        inner.addLayout(status_row)

        self.chat_display = QTextEdit()
        self.chat_display.setReadOnly(True)
        self.chat_display.setMinimumHeight(220)
        self.chat_display.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        inner.addWidget(self.chat_display)

        input_row = QHBoxLayout()
        input_row.setSpacing(6)
        self.input_box = QLineEdit()
        self.input_box.setPlaceholderText("Ask about your screen…")
        self.input_box.returnPressed.connect(self._on_send)
        self.send_btn = QPushButton("Send")
        self.send_btn.setObjectName("send_btn")
        self.send_btn.clicked.connect(self._on_send)
        input_row.addWidget(self.input_box)
        input_row.addWidget(self.send_btn)
        inner.addLayout(input_row)

        grip_row = QHBoxLayout()
        grip_row.setContentsMargins(0, 0, 0, 0)
        grip_row.addStretch()
        resize_grip = QLabel("⋰")
        resize_grip.setObjectName("resize_grip")
        resize_grip.setToolTip("Drag to resize")
        grip_row.addWidget(resize_grip, alignment=Qt.AlignmentFlag.AlignBottom)
        inner.addLayout(grip_row)

        outer.addWidget(panel)

    def _position_top_center(self) -> None:
        screen = QApplication.primaryScreen()
        if screen:
            geo = screen.availableGeometry()
            self.move(geo.center().x() - self.width() // 2, geo.top() + 60)

    def _on_send(self) -> None:
        text = self.input_box.text().strip()
        if not text:
            return
        self.input_box.clear()
        self._received_token = False
        self._set_thinking(True)

        self.chat_display.append(f"<b>You:</b> {text}")
        self.chat_display.append("<b>Assistant:</b> ")

        send_image = should_send_image(
            text,
            has_image=self.current_b64 is not None,
            image_sent_for_capture=self._image_sent_for_capture,
        )
        image_payload = self.current_b64 if send_image else None
        if send_image and self.current_b64:
            self._image_sent_for_capture = True

        self._thread = QThread(self)
        self._worker = _StreamWorker(text, image_payload)
        self._worker.moveToThread(self._thread)

        self._thread.started.connect(self._worker.run)
        self._worker.token_received.connect(self._append_token)
        self._worker.finished_ok.connect(self._on_stream_done)
        self._worker.error_occurred.connect(self._on_stream_error)
        self._worker.finished_ok.connect(self._thread.quit)
        self._worker.error_occurred.connect(self._thread.quit)
        self._thread.finished.connect(self._worker.deleteLater)
        self._thread.finished.connect(self._thread.deleteLater)

        self._thread.start()

    def _append_token(self, token: str) -> None:
        if not self._received_token:
            self._received_token = True
            self._hide_spinner()
        cursor = self.chat_display.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        cursor.insertText(token)
        self.chat_display.setTextCursor(cursor)
        self.chat_display.ensureCursorVisible()

    def _on_stream_done(self) -> None:
        if not self._received_token:
            cursor = self.chat_display.textCursor()
            cursor.movePosition(cursor.MoveOperation.End)
            cursor.insertHtml(
                "<br><span style='color:#FF6060'>[Error] No response from model. "
                f"Check Ollama is running and run: ollama pull {OLLAMA_MODEL}</span>"
            )
            self.chat_display.setTextCursor(cursor)
        self.chat_display.append("")
        self._set_thinking(False)
        self.status_label.setText("Ready — capture again or continue asking")

    def _tick_thinking_timer(self) -> None:
        self._thinking_elapsed += 1
        self.status_label.setText(
            f"Thinking… {self._thinking_elapsed}s "
            "(first reply on CPU can take 1–2 min)"
        )

    def _on_stream_error(self, msg: str) -> None:
        cursor = self.chat_display.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        cursor.insertHtml(f"<br><span style='color:#FF6060'>[Error] {msg}</span>")
        self.chat_display.setTextCursor(cursor)
        self.chat_display.append("")
        self._set_thinking(False)
        self.status_label.setText("Error — see message above")

    def _hide_spinner(self) -> None:
        self.loading_spinner.stop()

    def _set_thinking(self, busy: bool) -> None:
        self.input_box.setEnabled(not busy)
        self.send_btn.setEnabled(not busy)
        if busy:
            self._thinking_elapsed = 0
            self.status_label.setText(
                "Thinking… 0s (first reply on CPU can take 1–2 min)"
            )
            self.loading_spinner.start()
            self._thinking_timer.start()
        else:
            self._thinking_timer.stop()
            self._hide_spinner()
            self.input_box.setFocus()

    def _thumbnail_width(self) -> int:
        return max(self.width() - 40, 200)

    def _capture_pil(self, capture: ScreenCapture):
        """Capture full-resolution PIL image (Qt grab first, then engine fallback)."""
        from PIL import Image

        qt_img = self._try_qt_capture_pil()
        if qt_img is not None:
            return qt_img
        return capture.capture_pil()

    def _try_qt_capture_pil(self) -> Optional["Image.Image"]:
        """PyQt screen grab when available (often fails on Wayland; portal is primary)."""
        from PIL import Image

        screen = QApplication.primaryScreen()
        if screen is None:
            return None
        pixmap = screen.grabWindow(0)
        if pixmap.isNull() or pixmap.width() == 0 or pixmap.height() == 0:
            return None
        qimg = pixmap.toImage().convertToFormat(QImage.Format.Format_RGB888)
        w, h = qimg.width(), qimg.height()
        ptr = qimg.bits()
        ptr.setsize(h * w * 3)
        pil_img = Image.frombytes("RGB", (w, h), bytes(ptr), "raw", "RGB")
        if pil_img.getbbox() is None or is_mostly_black(pil_img):
            return None
        return pil_img

    def _update_thumbnail(self, b64: str) -> bool:
        raw = base64.b64decode(b64)
        pixmap = QPixmap()
        ok = pixmap.loadFromData(raw)
        if not ok or pixmap.isNull():
            return False
        scaled = pixmap.scaled(
            self._thumbnail_width(),
            140,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.screenshot_label.setPixmap(scaled)
        return True

    def _in_resize_grip(self, pos: QPoint) -> bool:
        return (
            pos.x() >= self.width() - _GRIP_SIZE
            and pos.y() >= self.height() - _GRIP_SIZE
        )

    def _in_title_bar(self, pos: QPoint) -> bool:
        return pos.y() <= _TITLE_BAR_HEIGHT

    def _is_over_button(self, pos: QPoint) -> bool:
        child = self.childAt(pos)
        while child is not None and child is not self:
            if isinstance(child, QPushButton):
                return True
            child = child.parentWidget()
        return False

    def _update_cursor(self, pos: QPoint) -> None:
        if self._in_resize_grip(pos):
            self.setCursor(Qt.CursorShape.SizeFDiagCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.current_b64 and self.screenshot_label.isVisible():
            self._update_thumbnail(self.current_b64)

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return

        pos = event.position().toPoint()
        if self._in_resize_grip(pos):
            self._resize_mode = True
            self._resize_origin = event.globalPosition().toPoint()
            self._resize_start_size = self.size()
            return

        if self._in_title_bar(pos) and not self._is_over_button(pos):
            self._drag_pos = (
                event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            )
            return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        pos = event.position().toPoint()

        if self._resize_mode and self._resize_origin and self._resize_start_size:
            delta = event.globalPosition().toPoint() - self._resize_origin
            new_w = max(self.minimumWidth(), self._resize_start_size.width() + delta.x())
            new_h = max(
                self.minimumHeight(), self._resize_start_size.height() + delta.y()
            )
            self.resize(new_w, new_h)
            return

        if event.buttons() & Qt.MouseButton.LeftButton and self._drag_pos is not None:
            self.move(event.globalPosition().toPoint() - self._drag_pos)
            return

        self._update_cursor(pos)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self._drag_pos = None
        self._resize_mode = False
        self._resize_origin = None
        self._resize_start_size = None
        self._update_cursor(event.position().toPoint())
        super().mouseReleaseEvent(event)

    def closeEvent(self, event) -> None:
        event.ignore()
        self.hide()
