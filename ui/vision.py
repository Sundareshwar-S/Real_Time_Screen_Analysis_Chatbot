"""Helpers for deciding when follow-up turns need a screenshot resent."""

from __future__ import annotations

_VISION_KEYWORDS = (
    "see",
    "screen",
    "screenshot",
    "image",
    "picture",
    "button",
    "click",
    "where",
    "color",
    "colour",
    "look",
    "visible",
    "display",
    "show",
    "window",
    "icon",
    "menu",
    "tab",
    "link",
    "text on",
    "read",
    "find",
    "locate",
    "highlight",
)


def needs_vision_context(user_text: str) -> bool:
    """True when a follow-up message likely requires re-sending the screenshot."""
    lower = user_text.lower()
    return any(keyword in lower for keyword in _VISION_KEYWORDS)


def should_send_image(
    user_text: str,
    *,
    has_image: bool,
    image_sent_for_capture: bool,
) -> bool:
    """Decide whether to attach the screenshot for this chat turn."""
    if not has_image:
        return False
    if not image_sent_for_capture:
        return True
    return needs_vision_context(user_text)
