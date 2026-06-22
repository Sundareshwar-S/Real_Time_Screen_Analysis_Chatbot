"""Full-screen screenshot crop dialog shown after capture."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple, Optional

from PIL import Image
from PyQt6.QtCore import Qt, QRect, QPoint, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from capture.engine import crop_image

MIN_CROP_SIZE = 10

_STYLE = """
QWidget#crop_bar {
    background-color: rgba(28, 28, 30, 235);
    border-radius: 8px;
}
QLabel#crop_hint {
    color: #AAAAAA;
    font-size: 13px;
}
QPushButton#crop_primary {
    background-color: rgba(60, 100, 200, 220);
    color: #FFFFFF;
    border: none;
    border-radius: 6px;
    font-size: 14px;
    padding: 8px 18px;
    min-width: 100px;
}
QPushButton#crop_primary:hover {
    background-color: rgba(80, 120, 230, 240);
}
QPushButton#crop_primary:disabled {
    background-color: rgba(50, 50, 55, 180);
    color: #666666;
}
QPushButton#crop_secondary {
    background-color: rgba(48, 48, 52, 220);
    color: #E8E8E8;
    border: 1px solid rgba(80, 80, 85, 180);
    border-radius: 6px;
    font-size: 14px;
    padding: 8px 18px;
    min-width: 100px;
}
QPushButton#crop_secondary:hover {
    background-color: rgba(60, 60, 65, 240);
}
QPushButton#crop_cancel {
    background: transparent;
    color: #888888;
    border: none;
    font-size: 14px;
    padding: 8px 14px;
}
QPushButton#crop_cancel:hover {
    color: #FF6060;
}
"""


class ImageRect(NamedTuple):
    left: int
    top: int
    width: int
    height: int


@dataclass
class CropResult:
    pil: Optional[Image.Image]
    cancelled: bool
    cropped: bool = False


def can_apply_crop(has_valid_selection: bool) -> bool:
    """True when Apply Crop should run (enabled button / Enter key)."""
    return has_valid_selection


def compute_display_layout(
    image_width: int,
    image_height: int,
    widget_width: int,
    widget_height: int,
    bar_height: int = 72,
) -> tuple[float, int, int, int, int]:
    """Return scale, offset_x, offset_y, display_w, display_h for letterboxed fit."""
    avail_w = max(widget_width, 1)
    avail_h = max(widget_height - bar_height, 1)
    scale = min(avail_w / image_width, avail_h / image_height)
    display_w = int(image_width * scale)
    display_h = int(image_height * scale)
    offset_x = (avail_w - display_w) // 2
    offset_y = (avail_h - display_h) // 2
    return scale, offset_x, offset_y, display_w, display_h


def widget_rect_to_image_rect(
    widget_rect: QRect,
    image_width: int,
    image_height: int,
    scale: float,
    offset_x: int,
    offset_y: int,
) -> ImageRect:
    """Map widget coordinates (inside letterboxed image) to original pixel rect."""
    norm = widget_rect.normalized()
    x1 = norm.left() - offset_x
    y1 = norm.top() - offset_y
    x2 = x1 + norm.width()
    y2 = y1 + norm.height()

    left = int(round(x1 / scale))
    top = int(round(y1 / scale))
    right = int(round(x2 / scale))
    bottom = int(round(y2 / scale))

    left = max(0, min(left, image_width - 1))
    top = max(0, min(top, image_height - 1))
    right = max(left + 1, min(right, image_width))
    bottom = max(top + 1, min(bottom, image_height))

    return ImageRect(left, top, right - left, bottom - top)


def crop_from_image_rect(original: Image.Image, rect: ImageRect) -> Image.Image:
    """Crop original image using an ImageRect (testable apply path)."""
    return crop_image(original, rect.left, rect.top, rect.width, rect.height)


class _CropCanvas(QWidget):
    """Draws the screenshot and rubber-band selection."""

    selection_changed = pyqtSignal(bool)

    def __init__(
        self,
        pixmap: QPixmap,
        image_size: tuple[int, int],
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._pixmap = pixmap
        self._image_w, self._image_h = image_size
        self._scale = 1.0
        self._offset_x = 0
        self._offset_y = 0
        self._display_w = 0
        self._display_h = 0
        self._drag_start: Optional[QPoint] = None
        self._selection = QRect()
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def selection_rect(self) -> QRect:
        return self._selection.normalized()

    def has_valid_selection(self) -> bool:
        sel = self.selection_rect()
        return sel.width() >= MIN_CROP_SIZE and sel.height() >= MIN_CROP_SIZE

    def image_rect(self) -> ImageRect:
        return widget_rect_to_image_rect(
            self.selection_rect(),
            self._image_w,
            self._image_h,
            self._scale,
            self._offset_x,
            self._offset_y,
        )

    def _notify_selection(self) -> None:
        self.selection_changed.emit(self.has_valid_selection())

    def _image_bounds(self) -> QRect:
        return QRect(
            self._offset_x,
            self._offset_y,
            self._display_w,
            self._display_h,
        )

    def _clamp_to_image(self, point: QPoint) -> QPoint:
        bounds = self._image_bounds()
        return QPoint(
            max(bounds.left(), min(point.x(), bounds.right())),
            max(bounds.top(), min(point.y(), bounds.bottom())),
        )

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._scale, self._offset_x, self._offset_y, self._display_w, self._display_h = (
            compute_display_layout(
                self._image_w,
                self._image_h,
                self.width(),
                self.height(),
                bar_height=0,
            )
        )
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        painter.fillRect(self.rect(), QColor(0, 0, 0, 200))

        target = self._image_bounds()
        scaled = self._pixmap.scaled(
            target.size(),
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        painter.drawPixmap(target.topLeft(), scaled)

        sel = self.selection_rect()
        if sel.width() > 0 and sel.height() > 0:
            painter.setPen(QPen(QColor(100, 150, 255, 255), 2))
            painter.setBrush(QColor(100, 150, 255, 40))
            painter.drawRect(sel)

            for region in (
                QRect(0, 0, self.width(), sel.top()),
                QRect(0, sel.top(), sel.left(), sel.height()),
                QRect(sel.right() + 1, sel.top(), self.width() - sel.right() - 1, sel.height()),
                QRect(0, sel.bottom() + 1, self.width(), self.height() - sel.bottom() - 1),
            ):
                if region.width() > 0 and region.height() > 0:
                    painter.fillRect(region, QColor(0, 0, 0, 120))

        painter.end()

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        bounds = self._image_bounds()
        if not bounds.contains(event.position().toPoint()):
            return
        self._drag_start = self._clamp_to_image(event.position().toPoint())
        self._selection = QRect(self._drag_start, self._drag_start)
        self._notify_selection()
        self.update()

    def mouseMoveEvent(self, event) -> None:
        if self._drag_start is None:
            super().mouseMoveEvent(event)
            return
        current = self._clamp_to_image(event.position().toPoint())
        self._selection = QRect(self._drag_start, current).normalized()
        self._notify_selection()
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_start = None
            self._notify_selection()
        super().mouseReleaseEvent(event)


class CropDialog(QDialog):
    """Fullscreen crop selector. Blocks until user confirms, skips, or cancels."""

    def __init__(self, pil_image: Image.Image, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._original = pil_image.convert("RGB")
        self._result = CropResult(pil=None, cancelled=True, cropped=False)

        screen = QApplication.primaryScreen()
        geo = screen.availableGeometry() if screen else None

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        if geo:
            self.setGeometry(geo)
        else:
            self.resize(1280, 720)

        self.setStyleSheet(_STYLE)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._canvas = _CropCanvas(self._pil_to_pixmap(self._original), self._original.size)
        self._canvas.selection_changed.connect(self._sync_apply_button)
        layout.addWidget(self._canvas, stretch=1)

        bar = QWidget()
        bar.setObjectName("crop_bar")
        bar_layout = QHBoxLayout(bar)
        bar_layout.setContentsMargins(16, 12, 16, 12)
        bar_layout.setSpacing(12)

        hint = QLabel("Drag to select a region, then Apply Crop — or use the full screen")
        hint.setObjectName("crop_hint")
        bar_layout.addWidget(hint, stretch=1)

        cancel_btn = QPushButton("Cancel")
        cancel_btn.setObjectName("crop_cancel")
        cancel_btn.clicked.connect(self._on_cancel)
        bar_layout.addWidget(cancel_btn)

        full_btn = QPushButton("Use Full Screen")
        full_btn.setObjectName("crop_secondary")
        full_btn.clicked.connect(self._on_full_screen)
        bar_layout.addWidget(full_btn)

        self._apply_btn = QPushButton("Apply Crop")
        self._apply_btn.setObjectName("crop_primary")
        self._apply_btn.setEnabled(False)
        self._apply_btn.clicked.connect(self._on_apply)
        bar_layout.addWidget(self._apply_btn)

        layout.addWidget(bar)

    @staticmethod
    def _pil_to_pixmap(pil_image: Image.Image) -> QPixmap:
        data = pil_image.tobytes("raw", "RGB")
        from PyQt6.QtGui import QImage

        qimg = QImage(
            data,
            pil_image.width,
            pil_image.height,
            pil_image.width * 3,
            QImage.Format.Format_RGB888,
        )
        return QPixmap.fromImage(qimg.copy())

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._canvas.setFocus()

    def run(self) -> CropResult:
        """Show dialog modally and return the crop outcome."""
        self.exec()
        return self._result

    def keyPressEvent(self, event) -> None:
        key = event.key()
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._on_apply()
        elif key == Qt.Key.Key_Escape:
            self._on_full_screen()
        else:
            super().keyPressEvent(event)

    def _sync_apply_button(self, valid: bool) -> None:
        self._apply_btn.setEnabled(valid)

    def _finish(self, result: CropResult) -> None:
        self._result = result
        self.accept()

    def _on_apply(self) -> None:
        if not can_apply_crop(self._canvas.has_valid_selection()):
            return
        rect = self._canvas.image_rect()
        cropped = crop_from_image_rect(self._original, rect)
        self._finish(CropResult(pil=cropped, cancelled=False, cropped=True))

    def _on_full_screen(self) -> None:
        self._finish(CropResult(pil=self._original, cancelled=False, cropped=False))

    def _on_cancel(self) -> None:
        self._finish(CropResult(pil=None, cancelled=True, cropped=False))
