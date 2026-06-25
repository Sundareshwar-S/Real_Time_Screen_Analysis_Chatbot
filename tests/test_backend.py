"""Integration tests for backend/main.py — FastAPI endpoints.

Uses FastAPI's TestClient (wraps Starlette's, based on requests) which correctly
fires ASGI lifespan startup/shutdown, so app.state resources are available.

Ollama is mocked at two levels:
  - health probe  → patch httpx.AsyncClient.get via mock on app.state.http_client
  - chat stream   → patch backend.main.stream_chat (async generator)
"""

import base64
import io
from typing import AsyncIterator
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.config import OLLAMA_MODEL
from backend.main import create_app
from memory.manager import ScreenMemory


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_b64_jpeg(width: int = 64, height: int = 64) -> str:
    img = Image.new("RGB", (width, height), color=(200, 100, 50))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


async def _token_gen(*tokens: str) -> AsyncIterator[str]:
    """Async generator — stands in for stream_chat."""
    for tok in tokens:
        yield tok


def _ok_tags() -> httpx.Response:
    return httpx.Response(200, json={"models": []})


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def tc():
    """TestClient that fires ASGI lifespan, making app.state available."""
    application = create_app()
    with TestClient(application) as c:
        yield c, application


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------

def test_health_ollama_reachable(tc):
    c, app = tc
    with patch("backend.main.probe_ollama", new=AsyncMock(return_value=("ready", None))):
        resp = c.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["ollama"] == "ready"
    assert body["model"] == OLLAMA_MODEL
    assert body.get("reason") is None


def test_health_ollama_not_ready(tc):
    c, app = tc
    with patch(
        "backend.main.probe_ollama",
        new=AsyncMock(return_value=("not_ready", "Model missing")),
    ):
        resp = c.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "degraded"
    assert body["ollama"] == "not_ready"
    assert body["reason"] == "Model missing"


def test_health_ollama_unreachable(tc):
    c, app = tc
    with patch(
        "backend.main.probe_ollama",
        new=AsyncMock(return_value=("unreachable", "connection refused")),
    ):
        resp = c.get("/health")
    assert resp.status_code == 200
    assert resp.json()["ollama"] == "unreachable"


# ---------------------------------------------------------------------------
# POST /chat — validation
# ---------------------------------------------------------------------------

def test_chat_empty_user_text_returns_422(tc):
    c, _ = tc
    resp = c.post("/chat", json={"user_text": "   "})
    assert resp.status_code == 422


def test_chat_missing_user_text_returns_422(tc):
    c, _ = tc
    resp = c.post("/chat", json={})
    assert resp.status_code == 422


# ---------------------------------------------------------------------------
# POST /chat — successful text-only stream
# ---------------------------------------------------------------------------

def test_chat_streams_tokens(tc):
    c, app = tc
    with patch("backend.main.probe_ollama", new=AsyncMock(return_value=("ready", None))):
        with patch("backend.main.stream_chat", return_value=_token_gen("Hello", " world")):
            resp = c.post("/chat", json={"user_text": "hi"})

    assert resp.status_code == 200
    assert resp.text == "Hello world"


def test_chat_returns_503_when_ollama_not_ready(tc):
    c, app = tc
    with patch(
        "backend.main.probe_ollama",
        new=AsyncMock(return_value=("not_ready", "pull the model")),
    ):
        resp = c.post("/chat", json={"user_text": "hi"})

    assert resp.status_code == 503
    assert resp.json()["ollama"] == "not_ready"


def test_chat_yields_error_on_ollama_http_failure(tc):
    c, app = tc

    async def _fail_gen(*args, **kwargs):
        resp = httpx.Response(404, request=httpx.Request("POST", "http://test/api/chat"))
        raise httpx.HTTPStatusError("404", request=resp.request, response=resp)
        yield ""  # pragma: no cover — makes this an async generator for the patch

    with patch("backend.main.probe_ollama", new=AsyncMock(return_value=("ready", None))):
        with patch("backend.main.stream_chat", side_effect=_fail_gen):
            resp = c.post("/chat", json={"user_text": "hi"})

    assert resp.status_code == 200
    assert resp.text.startswith("[Error]")


# ---------------------------------------------------------------------------
# POST /chat — image is forwarded
# ---------------------------------------------------------------------------

def test_chat_with_image_passes_image_b64(tc):
    c, app = tc
    img_b64 = _make_b64_jpeg()

    captured: list = []

    async def _capture(http_client, user_text, image_b64, history):
        captured.append(image_b64)
        yield "ok"

    with patch("backend.main.probe_ollama", new=AsyncMock(return_value=("ready", None))):
        with patch("backend.main.stream_chat", side_effect=_capture):
            resp = c.post("/chat", json={"user_text": "describe", "image_b64": img_b64})

    assert resp.status_code == 200
    assert captured[0] == img_b64


def test_chat_without_image_passes_none(tc):
    c, app = tc

    captured: list = []

    async def _capture(http_client, user_text, image_b64, history):
        captured.append(image_b64)
        yield "ok"

    with patch("backend.main.probe_ollama", new=AsyncMock(return_value=("ready", None))):
        with patch("backend.main.stream_chat", side_effect=_capture):
            resp = c.post("/chat", json={"user_text": "follow-up"})

    assert resp.status_code == 200
    assert captured[0] is None


# ---------------------------------------------------------------------------
# Memory integration: history grows across requests
# ---------------------------------------------------------------------------

def test_memory_accumulates_across_requests(tc):
    c, app = tc

    histories: list = []

    async def _capture(http_client, user_text, image_b64, history):
        histories.append(list(history))
        yield "answer"

    with patch("backend.main.probe_ollama", new=AsyncMock(return_value=("ready", None))):
        with patch("backend.main.stream_chat", side_effect=_capture):
            c.post("/chat", json={"user_text": "first"})
            c.post("/chat", json={"user_text": "second"})

    # First request should see empty history
    assert histories[0] == []
    # Second request should see user turn 1 and assistant turn 1 in history
    roles = [m["role"] for m in histories[1]]
    assert "user" in roles
    assert "assistant" in roles
    contents = [m["content"] for m in histories[1]]
    assert "first" in contents
    assert "answer" in contents
