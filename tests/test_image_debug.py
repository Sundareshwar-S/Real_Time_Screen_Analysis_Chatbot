"""Tests for backend/image_debug.py."""

import base64
import io
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image

from backend.image_debug import (
    DEBUG_IMAGE_PATH,
    log_image_payload,
    save_last_image,
    vision_user_content,
)


def _make_b64_jpeg(width: int = 64, height: int = 64) -> str:
    img = Image.new("RGB", (width, height), color=(100, 150, 200))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def test_vision_user_content_prefixes_when_image_present() -> None:
    assert vision_user_content("hello", "abc") == "[Single attached image] hello"


def test_vision_user_content_unchanged_without_image() -> None:
    assert vision_user_content("hello", None) == "hello"


def test_log_image_payload_no_image(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("DEBUG"):
        log_image_payload(None)
    assert "no image attached" in caplog.text


def test_log_image_payload_logs_dimensions(caplog: pytest.LogCaptureFixture) -> None:
    b64 = _make_b64_jpeg(120, 80)
    with caplog.at_level("DEBUG"):
        log_image_payload(b64)
    assert "images=1" in caplog.text
    assert "size=120x80" in caplog.text


def test_save_last_image_writes_file(tmp_path: Path) -> None:
    b64 = _make_b64_jpeg()
    target = tmp_path / "last_sent.jpg"
    with patch("backend.image_debug.DEBUG_IMAGE_PATH", target):
        with patch("backend.image_debug.DEBUG_SAVE_LAST_IMAGE", True):
            save_last_image(b64)
    assert target.exists()
    assert target.read_bytes() == base64.b64decode(b64)


def test_save_last_image_skipped_when_disabled() -> None:
    b64 = _make_b64_jpeg()
    with patch("backend.image_debug.DEBUG_SAVE_LAST_IMAGE", False):
        save_last_image(b64)
    # Default path should not be created by this test run when disabled.
    if DEBUG_IMAGE_PATH.exists():
        mtime_before = DEBUG_IMAGE_PATH.stat().st_mtime
        save_last_image(b64)
        assert DEBUG_IMAGE_PATH.stat().st_mtime == mtime_before
