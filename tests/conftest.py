"""pytest configuration. Ensures local packages are resolvable on sys.path."""

import pytest
from PIL import Image

from capture.engine import ScreenCapture

_FAKE_FRAME = Image.new("RGB", (320, 200), color=(90, 140, 210))


@pytest.fixture(scope="module", autouse=True)
def _mock_screen_grab() -> None:
    """Headless/Wayland CI often returns black from mss; use a solid test pattern."""
    ScreenCapture._capture_portal = lambda self: _FAKE_FRAME.copy()  # type: ignore[method-assign]
    ScreenCapture._capture_mss = lambda self, region=None: _FAKE_FRAME.copy()  # type: ignore[method-assign]
    ScreenCapture._capture_external = lambda self: None  # type: ignore[method-assign]
    yield


@pytest.fixture(scope="module")
def screen_capture() -> ScreenCapture:
    """Shared ScreenCapture instance for the test module."""
    return ScreenCapture()
