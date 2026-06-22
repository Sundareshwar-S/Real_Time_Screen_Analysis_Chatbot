"""Screen capture engine. Returns base64-encoded JPEG."""

from __future__ import annotations

import base64
import io
import logging
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import TypedDict

import mss
from PIL import Image

from backend.config import CAPTURE_JPEG_QUALITY, CAPTURE_MAX_HEIGHT, CAPTURE_MAX_WIDTH

logger = logging.getLogger(__name__)


class Region(TypedDict):
    top: int
    left: int
    width: int
    height: int


def _mean_brightness(img: Image.Image, sample: int = 64) -> float:
    """Average RGB brightness on a downsampled grid (0 = black, 255 = white)."""
    thumb = img.convert("RGB")
    thumb.thumbnail((sample, sample), Image.Resampling.LANCZOS)
    pixels = list(thumb.getdata())
    if not pixels:
        return 0.0
    total = sum(sum(p) for p in pixels)
    return total / (len(pixels) * 3)


def is_mostly_black(img: Image.Image, threshold: float = 5.0) -> bool:
    return _mean_brightness(img) < threshold


def crop_image(
    img: Image.Image, left: int, top: int, width: int, height: int
) -> Image.Image:
    """Crop a region from img, clamping to image bounds (minimum 1×1)."""
    w, h = img.size
    left = max(0, min(left, w - 1))
    top = max(0, min(top, h - 1))
    right = max(left + 1, min(left + width, w))
    bottom = max(top + 1, min(top + height, h))
    return img.crop((left, top, right, bottom))


def _portal_snapshot(pictures_dir: Path) -> dict[Path, float]:
    """Paths and mtimes already present before a portal capture request."""
    snap: dict[Path, float] = {}
    for path in pictures_dir.glob("Screenshot*.png"):
        try:
            snap[path.resolve()] = path.stat().st_mtime
        except OSError:
            continue
    return snap


def _portal_is_new_file(
    path: Path, snapshot: dict[Path, float], before: float, min_bytes: int = 4096
) -> bool:
    """True when GNOME created a new screenshot file for this capture request."""
    try:
        resolved = path.resolve()
        st = path.stat()
    except OSError:
        return False
    if st.st_size < min_bytes:
        return False
    if resolved not in snapshot:
        return st.st_mtime >= before - 0.5
    return st.st_mtime > snapshot[resolved] + 1e-3


def _portal_size_stable(path: Path, min_bytes: int = 4096) -> bool:
    """Wait briefly and confirm the PNG is fully flushed to disk."""
    try:
        size_a = path.stat().st_size
        if size_a < min_bytes:
            return False
        time.sleep(0.05)
        size_b = path.stat().st_size
        return size_a == size_b
    except OSError:
        return False


def _load_image_file(path: Path) -> Image.Image | None:
    """Read a PNG from disk; return None if still being written."""
    try:
        data = path.read_bytes()
        img = Image.open(io.BytesIO(data))
        img.load()
        return img.convert("RGB")
    except (OSError, Image.UnidentifiedImageError):
        return None


class ScreenCapture:
    def __init__(self) -> None:
        self.max_width = CAPTURE_MAX_WIDTH
        self.max_height = CAPTURE_MAX_HEIGHT
        self.jpeg_quality = CAPTURE_JPEG_QUALITY

    def capture_pil(self, region: Region | None = None) -> Image.Image:
        """Capture screen and return a full-resolution PIL image (no encode)."""
        return self._capture_pil(region)

    def capture_and_encode(self, region: Region | None = None) -> str:
        """Capture screen, resize, compress, base64-encode. All in-memory."""
        img = self.capture_pil(region)
        return self.encode_image(img)

    def encode_image(self, img: Image.Image) -> str:
        """Resize and JPEG-encode an existing PIL image."""
        resized = img.copy()
        resized.thumbnail((self.max_width, self.max_height), Image.LANCZOS)
        return self._encode(resized)

    def save_debug_jpeg(self, path: str, region: Region | None = None) -> None:
        """Capture, resize, write JPEG to disk. Only method allowed to touch filesystem."""
        img = self._capture_pil(region)
        resized = img.copy()
        resized.thumbnail((self.max_width, self.max_height), Image.LANCZOS)
        resized.save(path, format="JPEG", quality=self.jpeg_quality)

    def _capture_pil(self, region: Region | None) -> Image.Image:
        """Capture via Wayland-friendly tools first, then mss; reject black frames."""
        wayland = bool(os.getenv("WAYLAND_DISPLAY"))
        attempts: list[tuple[str, Image.Image | None]] = []

        if wayland:
            # grim is fast (stdout); try before slow portal polling.
            attempts.append(("external", self._capture_external()))
            attempts.append(("portal", self._capture_portal()))

        attempts.append(("mss", self._capture_mss(region)))

        if not wayland:
            attempts.append(("external", self._capture_external()))

        chosen: Image.Image | None = None
        chosen_via = "none"
        for via, img in attempts:
            if img is None:
                continue
            if not is_mostly_black(img):
                chosen = img
                chosen_via = via
                break
            if chosen is None:
                chosen = img
                chosen_via = via

        if chosen is None or is_mostly_black(chosen):
            raise RuntimeError(
                "Screen capture failed (all methods returned empty/black). "
                "On Wayland, run ./start.sh without sudo, or use sudo ./start.sh "
                "(UI runs as your user). Ensure DBUS_SESSION_BUS_ADDRESS is set."
            )

        logger.info(
            "Screen captured via %s (%sx%s, brightness=%.1f)",
            chosen_via,
            chosen.width,
            chosen.height,
            _mean_brightness(chosen),
        )
        return chosen

    def _capture_mss(self, region: Region | None) -> Image.Image | None:
        try:
            with mss.MSS() as sct:
                monitor = region or sct.monitors[1]
                raw = sct.grab(monitor)
            return Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
        except Exception as exc:
            logger.warning("mss capture failed: %s", exc)
            return None

    def _capture_portal(self) -> Image.Image | None:
        """GNOME/KDE Wayland screenshot via xdg-desktop-portal (gdbus)."""
        if not shutil.which("gdbus"):
            return None
        if not os.getenv("DBUS_SESSION_BUS_ADDRESS"):
            logger.warning("portal capture skipped: DBUS_SESSION_BUS_ADDRESS unset")
            return None

        pictures_dir = Path(
            os.environ.get("XDG_PICTURES_DIR", str(Path.home() / "Pictures"))
        )
        if not pictures_dir.is_dir():
            return None

        snapshot = _portal_snapshot(pictures_dir)
        before = time.time()
        try:
            call = subprocess.run(
                [
                    "gdbus",
                    "call",
                    "--session",
                    "--dest",
                    "org.freedesktop.portal.Desktop",
                    "--object-path",
                    "/org/freedesktop/portal/desktop",
                    "--method",
                    "org.freedesktop.portal.Screenshot.Screenshot",
                    "",
                    "{'interactive': <false>, 'modal': <false>}",
                ],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
        except subprocess.TimeoutExpired:
            logger.warning("portal gdbus call timed out")
            return None

        if call.returncode != 0:
            logger.warning(
                "portal Screenshot call failed (rc=%s): %s",
                call.returncode,
                (call.stderr or "")[:200],
            )
            return None

        for _ in range(80):
            time.sleep(0.125)
            candidates = [
                p
                for p in pictures_dir.glob("Screenshot*.png")
                if _portal_is_new_file(p, snapshot, before)
            ]
            if not candidates:
                continue
            latest = max(candidates, key=lambda p: p.stat().st_mtime)
            if not _portal_size_stable(latest):
                continue
            img = _load_image_file(latest)
            if img is None:
                continue
            if not is_mostly_black(img):
                return img

        logger.warning("portal capture timed out waiting for new screenshot file")
        return None

    def _capture_external(self) -> Image.Image | None:
        """Use desktop tools that work on Wayland (grim/gnome-screenshot/spectacle)."""
        if not any(
            shutil.which(t) for t in ("grim", "gnome-screenshot", "spectacle")
        ):
            return None

        fd, path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        try:
            if shutil.which("grim"):
                r = subprocess.run(
                    ["grim", "-"],
                    capture_output=True,
                    timeout=15,
                    check=False,
                )
                if r.returncode == 0 and r.stdout:
                    return Image.open(io.BytesIO(r.stdout)).convert("RGB")

            if shutil.which("gnome-screenshot"):
                r = subprocess.run(
                    ["gnome-screenshot", "-f", path],
                    capture_output=True,
                    timeout=15,
                    check=False,
                )
                if r.returncode == 0 and os.path.getsize(path) > 0:
                    return Image.open(path).convert("RGB")

            if shutil.which("spectacle"):
                r = subprocess.run(
                    ["spectacle", "-b", "-n", "-o", path],
                    capture_output=True,
                    timeout=15,
                    check=False,
                )
                if r.returncode == 0 and os.path.getsize(path) > 0:
                    return Image.open(path).convert("RGB")
        except (OSError, subprocess.TimeoutExpired, Image.UnidentifiedImageError) as exc:
            logger.warning("external capture failed: %s", exc)
            return None
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass
        return None

    def _encode(self, img: Image.Image) -> str:
        """JPEG-compress to BytesIO, return base64 UTF-8 string."""
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=self.jpeg_quality)
        return base64.b64encode(buf.getvalue()).decode("utf-8")


# Backward-compatible class attributes for tests referencing ScreenCapture.MAX_WIDTH
ScreenCapture.MAX_WIDTH = CAPTURE_MAX_WIDTH
ScreenCapture.MAX_HEIGHT = CAPTURE_MAX_HEIGHT
ScreenCapture.JPEG_QUALITY = CAPTURE_JPEG_QUALITY
