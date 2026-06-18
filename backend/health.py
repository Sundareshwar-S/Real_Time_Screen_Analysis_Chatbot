"""Ollama readiness probes shared by /health and startup diagnostics."""

from __future__ import annotations

import logging
from typing import Optional

import httpx

from backend.config import OLLAMA_BASE_URL, OLLAMA_MODEL

logger = logging.getLogger(__name__)

# User-facing guidance when the vision model is missing from the local store.
MODEL_PULL_HINT = (
    f"Model '{OLLAMA_MODEL}' is not available. Run ./start.sh to auto-pull, or manually:\n"
    f"  OLLAMA_MODELS=\"$(pwd)/models\" ollama pull {OLLAMA_MODEL}"
)


async def probe_ollama(
    client: httpx.AsyncClient,
    *,
    base_url: str = OLLAMA_BASE_URL,
    model: str = OLLAMA_MODEL,
    timeout: float = 3.0,
) -> tuple[str, Optional[str]]:
    """Return (ollama_status, reason).

    Status values:
      - ``ready``       — tags reachable and requested model is present
      - ``not_ready``   — Ollama up but model missing or chat probe failed
      - ``unreachable`` — cannot connect to Ollama
    """
    tags_url = f"{base_url}/api/tags"
    try:
        resp = await client.get(tags_url, timeout=timeout)
    except (httpx.ConnectError, httpx.TimeoutException) as exc:
        logger.debug("Ollama unreachable at %s: %s", base_url, exc)
        return "unreachable", f"Cannot connect to Ollama at {base_url}"

    if resp.status_code != 200:
        return "not_ready", f"Ollama /api/tags returned HTTP {resp.status_code}"

    try:
        data = resp.json()
    except ValueError:
        return "not_ready", "Ollama /api/tags returned invalid JSON"

    models = data.get("models") or []
    names = {m.get("name", "").split(":")[0] for m in models}
    full_names = {m.get("name", "") for m in models}

    model_base = model.split(":")[0]
    model_present = model in full_names or model_base in names or any(
        n.startswith(f"{model_base}:") for n in full_names
    )

    if not model_present:
        return "not_ready", MODEL_PULL_HINT

    chat_url = f"{base_url}/api/chat"
    try:
        chat_resp = await client.post(
            chat_url,
            json={
                "model": model,
                "messages": [{"role": "user", "content": "ping"}],
                "stream": False,
                "options": {"num_predict": 1},
            },
            timeout=timeout,
        )
    except (httpx.ConnectError, httpx.TimeoutException) as exc:
        return "not_ready", f"Ollama chat probe failed: {exc}"

    if chat_resp.status_code == 404:
        return "not_ready", MODEL_PULL_HINT
    if chat_resp.status_code >= 400:
        return "not_ready", f"Ollama /api/chat returned HTTP {chat_resp.status_code}"

    return "ready", None
