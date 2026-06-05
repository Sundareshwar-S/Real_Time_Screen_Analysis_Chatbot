"""Ollama HTTP client: message building and streaming chat."""

import json
import logging
from typing import AsyncIterator, Optional

import httpx

from backend.config import OLLAMA_BASE_URL, OLLAMA_MODEL
from backend.prompt import SYSTEM_PROMPT

logger = logging.getLogger(__name__)

_CHAT_URL = f"{OLLAMA_BASE_URL}/api/chat"


def build_messages(
    user_text: str,
    image_b64: Optional[str],
    history: list[dict],
) -> list[dict]:
    """Assemble the Ollama-native messages list.

    Ollama vision format: images are a top-level list on the message dict,
    NOT the OpenAI image_url nested structure.

    Args:
        user_text: The user's typed message for this turn.
        image_b64: Base64-encoded JPEG screenshot (current turn only), or None.
        history: Prior turns from ScreenMemory.to_ollama_messages().

    Returns:
        Full messages list: [system, *history, current_user_turn]
    """
    msgs: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    msgs.extend(history)

    user_msg: dict = {"role": "user", "content": user_text}
    if image_b64:
        user_msg["images"] = [image_b64]
    msgs.append(user_msg)

    return msgs


async def stream_chat(
    client: httpx.AsyncClient,
    user_text: str,
    image_b64: Optional[str],
    history: list[dict],
) -> AsyncIterator[str]:
    """Stream token strings from Ollama, yielding only non-empty content.

    Parses Ollama's newline-delimited JSON format. Malformed lines are
    logged and skipped rather than crashing the stream.

    Raises:
        httpx.HTTPStatusError: if Ollama returns a 4xx/5xx before streaming.
    """
    messages = build_messages(user_text, image_b64, history)
    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": True,
    }

    async with client.stream("POST", _CHAT_URL, json=payload) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.strip():
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                logger.warning("Malformed Ollama line skipped: %r", line[:120])
                continue

            if data.get("done"):
                break

            token: str = data.get("message", {}).get("content", "")
            if token:
                yield token
