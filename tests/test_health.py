"""Tests for backend/health.py Ollama readiness probes."""

from unittest.mock import AsyncMock

import httpx
import pytest

from backend.config import OLLAMA_MODEL
from backend.health import MODEL_PULL_HINT, _chat_probe_error, probe_ollama


def _tags_response(models: list[dict]) -> httpx.Response:
    return httpx.Response(200, json={"models": models})


def test_chat_probe_error_mllama_upgrade_hint():
    resp = httpx.Response(
        500,
        json={"error": "error loading model: unknown model architecture: 'mllama'"},
    )
    reason = _chat_probe_error(resp)
    assert "mllama" in reason.lower()
    assert "llava:7b" in reason


@pytest.mark.asyncio
async def test_probe_ready_when_model_present_and_chat_ok():
    client = AsyncMock()
    client.get = AsyncMock(
        return_value=_tags_response([{"name": OLLAMA_MODEL}])
    )
    client.post = AsyncMock(return_value=httpx.Response(200, json={"message": {"content": "ok"}}))

    status, reason = await probe_ollama(client, model=OLLAMA_MODEL)

    assert status == "ready"
    assert reason is None


@pytest.mark.asyncio
async def test_probe_not_ready_when_model_missing():
    client = AsyncMock()
    client.get = AsyncMock(return_value=_tags_response([{"name": "llama3.2:latest"}]))

    status, reason = await probe_ollama(client, model=OLLAMA_MODEL)

    assert status == "not_ready"
    assert reason == MODEL_PULL_HINT


@pytest.mark.asyncio
async def test_probe_unreachable_on_connect_error():
    client = AsyncMock()
    client.get = AsyncMock(side_effect=httpx.ConnectError("refused"))

    status, reason = await probe_ollama(client)

    assert status == "unreachable"
    assert reason is not None


@pytest.mark.asyncio
async def test_probe_not_ready_when_chat_returns_404():
    client = AsyncMock()
    client.get = AsyncMock(return_value=_tags_response([{"name": "llava:7b"}]))
    client.post = AsyncMock(return_value=httpx.Response(404, json={"error": "not found"}))

    status, reason = await probe_ollama(client, model=OLLAMA_MODEL)

    assert status == "not_ready"
    assert reason == MODEL_PULL_HINT


@pytest.mark.asyncio
async def test_probe_not_ready_when_mllama_unsupported():
    client = AsyncMock()
    client.get = AsyncMock(
        return_value=_tags_response([{"name": "llama3.2-vision:11b"}])
    )
    client.post = AsyncMock(
        return_value=httpx.Response(
            500,
            json={"error": "unknown model architecture: 'mllama'"},
        )
    )

    status, reason = await probe_ollama(client, model="llama3.2-vision:11b")

    assert status == "not_ready"
    assert reason is not None
    assert "mllama" in reason.lower()
