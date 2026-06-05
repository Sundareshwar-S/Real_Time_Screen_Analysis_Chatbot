"""Sliding-window conversation memory with optional screenshot thumbnails."""

import base64
import io
from dataclasses import dataclass, field
from typing import Optional

from PIL import Image


@dataclass
class Turn:
    role: str                       # "user" or "assistant"
    text: str
    thumb_b64: Optional[str] = None  # 256px JPEG thumbnail, set for user turns that had a screenshot


class ScreenMemory:
    """Stores the last `window_size` conversation pairs (user + assistant turns).

    History returned by `to_ollama_messages()` is text-only to avoid injecting
    multiple image token sets into the context window. Only the current request
    carries the full-resolution screenshot.
    """

    THUMB_SIZE: int = 256
    THUMB_QUALITY: int = 60

    def __init__(self, window_size: int = 10) -> None:
        self.window_size = window_size
        self.turns: list[Turn] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add(self, role: str, text: str, image_b64: Optional[str] = None) -> None:
        """Append a turn. Prunes oldest entries when buffer exceeds window."""
        thumb = self._make_thumb(image_b64) if image_b64 else None
        self.turns.append(Turn(role=role, text=text, thumb_b64=thumb))
        max_turns = self.window_size * 2
        if len(self.turns) > max_turns:
            self.turns = self.turns[-max_turns:]

    def to_ollama_messages(self) -> list[dict]:
        """Return the sliding window as Ollama-native message dicts (text-only history)."""
        result = []
        window = self.turns[-(self.window_size * 2):]
        for turn in window:
            result.append({"role": turn.role, "content": turn.text})
        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _make_thumb(self, b64: str) -> str:
        """Decode a full-res base64 JPEG, shrink to THUMB_SIZE, re-encode."""
        raw = base64.b64decode(b64)
        img = Image.open(io.BytesIO(raw))
        img.thumbnail((self.THUMB_SIZE, self.THUMB_SIZE), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=self.THUMB_QUALITY)
        return base64.b64encode(buf.getvalue()).decode("utf-8")
