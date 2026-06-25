"""Tests for backend/prompt.py vision contract."""

from backend.prompt import SYSTEM_PROMPT


def test_system_prompt_describes_single_image() -> None:
    lower = SYSTEM_PROMPT.lower()
    assert "one image" in lower
    assert "cropped" in lower
    assert "do not invent" in lower
