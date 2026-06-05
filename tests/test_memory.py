"""Tests for memory/manager.py — ScreenMemory."""

import base64
import io

import pytest
from PIL import Image

from memory.manager import ScreenMemory, Turn


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_b64_jpeg(width: int = 512, height: int = 512) -> str:
    """Return a base64-encoded JPEG of a solid-colour image."""
    img = Image.new("RGB", (width, height), color=(100, 149, 237))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


SAMPLE_B64 = _make_b64_jpeg()


# ---------------------------------------------------------------------------
# Turn dataclass
# ---------------------------------------------------------------------------

def test_turn_defaults():
    t = Turn(role="user", text="hello")
    assert t.thumb_b64 is None


# ---------------------------------------------------------------------------
# add() and pruning
# ---------------------------------------------------------------------------

def test_add_stores_turns():
    mem = ScreenMemory(window_size=10)
    mem.add("user", "hi")
    mem.add("assistant", "hello back")
    assert len(mem.turns) == 2


def test_add_with_image_creates_thumbnail():
    mem = ScreenMemory()
    mem.add("user", "describe this", SAMPLE_B64)
    assert mem.turns[0].thumb_b64 is not None


def test_pruning_keeps_last_k_pairs():
    mem = ScreenMemory(window_size=3)
    for i in range(10):
        mem.add("user", f"msg {i}")
        mem.add("assistant", f"reply {i}")
    # window_size * 2 = 6 messages max
    assert len(mem.turns) <= 6


def test_pruning_exact_boundary():
    mem = ScreenMemory(window_size=2)
    for i in range(5):
        mem.add("user", f"u{i}")
        mem.add("assistant", f"a{i}")
    assert len(mem.turns) == 4  # 2 pairs = 4 messages


# ---------------------------------------------------------------------------
# Thumbnail dimensions
# ---------------------------------------------------------------------------

def test_thumbnail_max_256px():
    mem = ScreenMemory()
    mem.add("user", "look", SAMPLE_B64)
    raw = base64.b64decode(mem.turns[0].thumb_b64)
    img = Image.open(io.BytesIO(raw))
    assert img.width <= 256
    assert img.height <= 256


def test_thumbnail_is_valid_jpeg():
    mem = ScreenMemory()
    mem.add("user", "look", SAMPLE_B64)
    raw = base64.b64decode(mem.turns[0].thumb_b64)
    img = Image.open(io.BytesIO(raw))
    assert img.format == "JPEG"


# ---------------------------------------------------------------------------
# to_ollama_messages() format
# ---------------------------------------------------------------------------

def test_text_only_turn_has_no_images_key():
    mem = ScreenMemory()
    mem.add("user", "hello")
    msgs = mem.to_ollama_messages()
    assert len(msgs) == 1
    assert "images" not in msgs[0]
    assert msgs[0]["role"] == "user"
    assert msgs[0]["content"] == "hello"


def test_assistant_turn_has_no_images_key():
    mem = ScreenMemory()
    mem.add("user", "hi")
    mem.add("assistant", "there")
    msgs = mem.to_ollama_messages()
    assert "images" not in msgs[1]


def test_history_with_image_strips_images_by_default():
    """Historical turns are returned as text-only to save vision tokens."""
    mem = ScreenMemory()
    mem.add("user", "look at this", SAMPLE_B64)
    mem.add("assistant", "I see cornflower blue")
    msgs = mem.to_ollama_messages()
    # Both turns should have no images (history policy: text-only)
    for msg in msgs:
        assert "images" not in msg


def test_to_ollama_messages_respects_window():
    mem = ScreenMemory(window_size=2)
    for i in range(6):
        mem.add("user", f"u{i}")
        mem.add("assistant", f"a{i}")
    msgs = mem.to_ollama_messages()
    assert len(msgs) <= 4  # window_size * 2


def test_to_ollama_messages_empty():
    mem = ScreenMemory()
    assert mem.to_ollama_messages() == []


def test_roles_preserved_in_output():
    mem = ScreenMemory()
    mem.add("user", "q")
    mem.add("assistant", "a")
    msgs = mem.to_ollama_messages()
    assert msgs[0]["role"] == "user"
    assert msgs[1]["role"] == "assistant"
