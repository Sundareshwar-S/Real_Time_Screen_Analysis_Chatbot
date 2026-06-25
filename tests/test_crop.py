"""Tests for crop helpers and coordinate mapping."""

import base64
import io

import pytest
from PIL import Image
from PyQt6.QtCore import QRect

from capture.engine import ScreenCapture, crop_image
from ui.crop import (
    ImageRect,
    can_apply_crop,
    compute_display_layout,
    crop_from_image_rect,
    widget_rect_to_image_rect,
)


@pytest.fixture
def rgb_image() -> Image.Image:
    return Image.new("RGB", (800, 600), color=(128, 64, 32))


def test_crop_image_clamps_out_of_bounds(rgb_image: Image.Image) -> None:
    cropped = crop_image(rgb_image, -50, -50, 900, 700)
    assert cropped.size == (800, 600)


def test_crop_image_extracts_region(rgb_image: Image.Image) -> None:
    cropped = crop_image(rgb_image, 100, 50, 200, 150)
    assert cropped.size == (200, 150)


def test_crop_image_minimum_one_pixel(rgb_image: Image.Image) -> None:
    cropped = crop_image(rgb_image, 799, 599, 0, 0)
    assert cropped.size[0] >= 1
    assert cropped.size[1] >= 1


def test_cropped_encode_respects_max_dimensions(rgb_image: Image.Image) -> None:
    capture = ScreenCapture()
    cropped = crop_image(rgb_image, 0, 0, 400, 300)
    result = capture.encode_image(cropped)
    img = Image.open(io.BytesIO(base64.b64decode(result)))
    assert img.width <= ScreenCapture.MAX_WIDTH
    assert img.height <= ScreenCapture.MAX_HEIGHT
    assert img.format == "JPEG"


def test_cropped_encode_valid_base64(rgb_image: Image.Image) -> None:
    capture = ScreenCapture()
    cropped = crop_image(rgb_image, 10, 10, 100, 100)
    result = capture.encode_image(cropped)
    assert isinstance(result, str)
    assert len(base64.b64decode(result)) > 0


def test_can_apply_crop_requires_valid_selection() -> None:
    assert can_apply_crop(False) is False
    assert can_apply_crop(True) is True


def test_compute_display_layout_letterboxes() -> None:
    scale, ox, oy, dw, dh = compute_display_layout(1920, 1080, 1920, 1080, bar_height=72)
    assert scale <= 1.0
    assert dw <= 1920
    assert dh <= 1008
    assert ox >= 0
    assert oy >= 0


def test_compute_display_layout_canvas_uses_full_height() -> None:
    """Canvas widget excludes the button bar; bar_height must be 0 there."""
    scale_full, _, _, _, dh_full = compute_display_layout(
        1920, 1080, 1920, 1008, bar_height=0
    )
    scale_buggy, _, _, _, dh_buggy = compute_display_layout(
        1920, 1080, 1920, 1008, bar_height=72
    )
    assert dh_full >= dh_buggy
    assert scale_full >= scale_buggy


def test_widget_rect_to_image_rect_identity_scale() -> None:
    rect = widget_rect_to_image_rect(
        QRect(100, 50, 200, 200),
        image_width=800,
        image_height=600,
        scale=1.0,
        offset_x=0,
        offset_y=0,
    )
    assert rect.left == 100
    assert rect.top == 50
    assert rect.width == 200
    assert rect.height == 200


def test_widget_rect_to_image_rect_scaled() -> None:
    scale, ox, oy, dw, dh = compute_display_layout(800, 600, 400, 300, bar_height=0)
    widget_rect = QRect(ox, oy, dw // 2, dh // 2)
    image_rect = widget_rect_to_image_rect(
        widget_rect, 800, 600, scale, ox, oy
    )
    assert image_rect.left >= 0
    assert image_rect.top >= 0
    assert image_rect.width >= 1
    assert image_rect.height >= 1
    assert image_rect.left + image_rect.width <= 800
    assert image_rect.top + image_rect.height <= 600


def test_crop_from_image_rect_round_trip(rgb_image: Image.Image) -> None:
    rect = ImageRect(left=100, top=50, width=200, height=150)
    cropped = crop_from_image_rect(rgb_image, rect)
    assert cropped.size == (200, 150)


def test_crop_encode_round_trip_preserves_size(rgb_image: Image.Image) -> None:
    """Cropped region survives JPEG encode/decode used by the chat pipeline."""
    rect = ImageRect(left=50, top=40, width=120, height=90)
    cropped = crop_from_image_rect(rgb_image, rect)
    capture = ScreenCapture()
    b64 = capture.encode_image(cropped)
    decoded = Image.open(io.BytesIO(base64.b64decode(b64)))
    assert decoded.size[0] <= ScreenCapture.MAX_WIDTH
    assert decoded.size[1] <= ScreenCapture.MAX_HEIGHT
    assert decoded.size == cropped.size
