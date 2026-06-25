"""Debug helpers for verifying vision payloads (single image contract)."""

from __future__ import annotations

import base64
import hashlib
import io
import logging
from pathlib import Path
from typing import Optional

from PIL import Image

from backend.config import DEBUG_SAVE_LAST_IMAGE

logger = logging.getLogger(__name__)

DEBUG_IMAGE_PATH = Path("data/debug/last_sent.jpg")

_VISION_USER_PREFIX = "[Single attached image] "


def vision_user_content(user_text: str, image_b64: Optional[str]) -> str:
    """Prefix user text when a vision payload is attached."""
    if not image_b64:
        return user_text
    return f"{_VISION_USER_PREFIX}{user_text}"


def log_image_payload(image_b64: Optional[str]) -> None:
    """Log image count, dimensions, and hash prefix at DEBUG level."""
    if not image_b64:
        logger.debug("Vision payload: no image attached")
        return

    try:
        raw = base64.b64decode(image_b64)
    except Exception as exc:
        logger.debug("Vision payload: images=1 base64_decode_failed=%s", exc)
        return

    digest = hashlib.sha256(raw).hexdigest()[:16]
    try:
        img = Image.open(io.BytesIO(raw))
        w, h = img.size
        logger.debug(
            "Vision payload: images=1 size=%dx%d sha256_prefix=%s bytes=%d",
            w,
            h,
            digest,
            len(raw),
        )
    except Exception as exc:
        logger.debug(
            "Vision payload: images=1 sha256_prefix=%s decode_failed=%s",
            digest,
            exc,
        )


def save_last_image(image_b64: Optional[str]) -> None:
    """When DEBUG_SAVE_LAST_IMAGE=1, persist the last JPEG sent to /chat."""
    if not DEBUG_SAVE_LAST_IMAGE or not image_b64:
        return
    raw = base64.b64decode(image_b64)
    DEBUG_IMAGE_PATH.parent.mkdir(parents=True, exist_ok=True)
    DEBUG_IMAGE_PATH.write_bytes(raw)
    logger.info("Saved last chat image to %s", DEBUG_IMAGE_PATH.resolve())
