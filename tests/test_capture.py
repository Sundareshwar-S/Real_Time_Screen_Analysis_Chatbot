"""Tests for capture/engine.py"""

import base64
import io
import os
import time

import pytest
from PIL import Image

from capture.engine import (
    Region,
    ScreenCapture,
    _portal_is_new_file,
    _portal_snapshot,
)


def test_returns_string(screen_capture: ScreenCapture) -> None:
    result = screen_capture.capture_and_encode()
    assert isinstance(result, str)
    assert len(result) > 0


def test_valid_base64(screen_capture: ScreenCapture) -> None:
    result = screen_capture.capture_and_encode()
    decoded = base64.b64decode(result)
    assert len(decoded) > 0


def test_output_is_jpeg(screen_capture: ScreenCapture) -> None:
    result = screen_capture.capture_and_encode()
    img = Image.open(io.BytesIO(base64.b64decode(result)))
    assert img.format == "JPEG"


def test_max_dimension_respected(screen_capture: ScreenCapture) -> None:
    result = screen_capture.capture_and_encode()
    img = Image.open(io.BytesIO(base64.b64decode(result)))
    assert img.width <= ScreenCapture.MAX_WIDTH
    assert img.height <= ScreenCapture.MAX_HEIGHT


def test_region_parameter_accepted(screen_capture: ScreenCapture) -> None:
    region: Region = {"top": 0, "left": 0, "width": 200, "height": 200}
    result = screen_capture.capture_and_encode(region=region)
    decoded = base64.b64decode(result)
    assert len(decoded) > 0


def test_save_debug_jpeg_creates_file(
    screen_capture: ScreenCapture, tmp_path: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "debug.jpg"
    screen_capture.save_debug_jpeg(str(out))
    assert out.exists()
    assert out.stat().st_size > 0


def test_portal_is_new_file_detects_new_path(tmp_path) -> None:
    pictures = tmp_path / "Pictures"
    pictures.mkdir()
    old = pictures / "Screenshot-1.png"
    old.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\0" * 5000)
    snap = _portal_snapshot(pictures)
    before = old.stat().st_mtime
    assert not _portal_is_new_file(old, snap, before)

    new = pictures / "Screenshot-2.png"
    new.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\0" * 5000)
    assert _portal_is_new_file(new, snap, before)


def test_portal_is_new_file_detects_mtime_bump(tmp_path) -> None:
    pictures = tmp_path / "Pictures"
    pictures.mkdir()
    path = pictures / "Screenshot-5.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\0" * 5000)
    snap = _portal_snapshot(pictures)
    before = path.stat().st_mtime
    time.sleep(1.1)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\1" * 5000)
    assert _portal_is_new_file(path, snap, before)


def test_no_temp_files_on_disk(screen_capture: ScreenCapture) -> None:
    before = set(os.listdir("."))
    screen_capture.capture_and_encode()
    after = set(os.listdir("."))
    assert after == before
