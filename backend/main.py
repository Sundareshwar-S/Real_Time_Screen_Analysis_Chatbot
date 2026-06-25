"""FastAPI app. POST /chat endpoint with SSE streaming to Ollama."""

import logging
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from backend.config import MEMORY_WINDOW_SIZE, OLLAMA_MODEL
from backend.health import MODEL_PULL_HINT, probe_ollama
from backend.image_debug import save_last_image
from backend.ollama_client import stream_chat
from backend.schemas import ChatRequest, HealthResponse, HistoryTurnResponse
from db.store import get_recent_turns, init_db, save_turn
from memory.manager import ScreenMemory

logger = logging.getLogger(__name__)

_STREAM_ERROR_PREFIX = "[Error] "


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Create shared resources on startup and release on shutdown."""
    init_db()
    app.state.http_client = httpx.AsyncClient(timeout=None)
    app.state.memory = ScreenMemory(window_size=MEMORY_WINDOW_SIZE)
    yield
    await app.state.http_client.aclose()


def create_app() -> FastAPI:
    app = FastAPI(title="ScreenChat Backend", lifespan=lifespan)

    @app.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        """Probe Ollama reachability and model readiness."""
        client: httpx.AsyncClient = request.app.state.http_client
        ollama_status, reason = await probe_ollama(client)
        return HealthResponse(
            status="ok" if ollama_status == "ready" else "degraded",
            ollama=ollama_status,
            model=OLLAMA_MODEL,
            reason=reason,
        )

    @app.post("/chat")
    async def chat(req: ChatRequest, request: Request) -> StreamingResponse:
        """Stream LLM tokens from Ollama for the given user message and screenshot."""
        client: httpx.AsyncClient = request.app.state.http_client
        memory: ScreenMemory = request.app.state.memory

        ollama_status, reason = await probe_ollama(client, timeout=5.0)
        if ollama_status != "ready":
            detail = reason or MODEL_PULL_HINT
            return JSONResponse(
                status_code=503,
                content={"detail": detail, "ollama": ollama_status, "model": OLLAMA_MODEL},
            )

        history = memory.to_ollama_messages()
        save_last_image(req.image_b64)

        async def token_stream():
            tokens: list[str] = []
            try:
                async for token in stream_chat(
                    client, req.user_text, req.image_b64, history
                ):
                    tokens.append(token)
                    yield token
            except httpx.HTTPStatusError as exc:
                msg = (
                    f"{_STREAM_ERROR_PREFIX}Ollama returned HTTP {exc.response.status_code}. "
                    f"{MODEL_PULL_HINT}"
                )
                logger.error("Ollama stream error: %s", exc)
                yield msg
            except Exception as exc:
                msg = f"{_STREAM_ERROR_PREFIX}Ollama request failed: {exc}"
                logger.error("Ollama stream error: %s", exc)
                yield msg
            finally:
                # Only persist when the model actually responded (not error prefix).
                assistant_text = "".join(tokens)
                if tokens and not assistant_text.startswith(_STREAM_ERROR_PREFIX):
                    memory.add("user", req.user_text, req.image_b64)
                    memory.add("assistant", assistant_text)
                    try:
                        thumb = (
                            memory.turns[-2].thumb_b64 if len(memory.turns) >= 2 else None
                        )
                        save_turn(req.user_text, assistant_text, thumb)
                    except Exception as db_exc:
                        logger.error("DB persist failed (non-fatal): %s", db_exc)

        return StreamingResponse(token_stream(), media_type="text/plain")

    @app.get("/history", response_model=list[HistoryTurnResponse])
    async def history(limit: int = 20) -> list[HistoryTurnResponse]:
        """Return the most recent persisted chat turns (newest last)."""
        turns = get_recent_turns(limit=min(limit, 200))
        return [
            HistoryTurnResponse(
                id=t.id,
                user_text=t.user_text,
                assistant_text=t.assistant_text,
                has_screenshot=t.screenshot_thumb is not None,
                created_at=t.created_at,
            )
            for t in turns
        ]

    return app


app = create_app()
