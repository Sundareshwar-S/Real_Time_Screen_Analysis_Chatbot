"""Ollama HTTP client: message building and streaming chat."""

import json
import logging
from typing import AsyncIterator, Optional

import httpx

from backend.config import (
    OLLAMA_BASE_URL,
    OLLAMA_KEEP_ALIVE,
    OLLAMA_MODEL,
    OLLAMA_NUM_CTX,
    OLLAMA_NUM_PREDICT,
    OLLAMA_TEMPERATURE,
)
from backend.image_debug import log_image_payload, vision_user_content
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
    log_image_payload(image_b64)

    msgs: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    msgs.extend(history)

    user_msg: dict = {"role": "user", "content": vision_user_content(user_text, image_b64)}
    if image_b64:
        user_msg["images"] = [image_b64]
    msgs.append(user_msg)

    return msgs


def build_chat_payload(
    user_text: str,
    image_b64: Optional[str],
    history: list[dict],
    *,
    stream: bool = True,
    keep_alive: Optional[str] = None,
) -> dict:
    """Build the Ollama /api/chat JSON body."""
    return {
        "model": OLLAMA_MODEL,
        "messages": build_messages(user_text, image_b64, history),
        "stream": stream,
        "keep_alive": keep_alive if keep_alive is not None else OLLAMA_KEEP_ALIVE,
        "options": {
            "num_ctx": OLLAMA_NUM_CTX,
            "num_predict": OLLAMA_NUM_PREDICT,
            "temperature": OLLAMA_TEMPERATURE,
        },
    }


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
    payload = build_chat_payload(user_text, image_b64, history, stream=True)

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
