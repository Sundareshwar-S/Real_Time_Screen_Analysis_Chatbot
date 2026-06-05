"""FastAPI app. POST /chat endpoint with SSE streaming to Ollama."""

import logging
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

from backend.config import OLLAMA_BASE_URL, OLLAMA_MODEL
from backend.ollama_client import stream_chat
from backend.schemas import ChatRequest, HealthResponse, HistoryTurnResponse
from db.store import get_recent_turns, init_db, save_turn
from memory.manager import ScreenMemory

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Create shared resources on startup and release on shutdown."""
    init_db()
    app.state.http_client = httpx.AsyncClient(timeout=None)
    app.state.memory = ScreenMemory(window_size=10)
    yield
    await app.state.http_client.aclose()


def create_app() -> FastAPI:
    app = FastAPI(title="ScreenChat Backend", lifespan=lifespan)

    @app.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> HealthResponse:
        """Probe Ollama reachability. Useful for pre-flight verification."""
        client: httpx.AsyncClient = request.app.state.http_client
        ollama_status = "unreachable"
        try:
            resp = await client.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=2.0)
            if resp.status_code == 200:
                ollama_status = "reachable"
        except Exception:
            pass
        return HealthResponse(status="ok", ollama=ollama_status, model=OLLAMA_MODEL)

    @app.post("/chat")
    async def chat(req: ChatRequest, request: Request) -> StreamingResponse:
        """Stream LLM tokens from Ollama for the given user message and screenshot."""
        client: httpx.AsyncClient = request.app.state.http_client
        memory: ScreenMemory = request.app.state.memory

        history = memory.to_ollama_messages()

        async def token_stream():
            tokens: list[str] = []
            try:
                async for token in stream_chat(
                    client, req.user_text, req.image_b64, history
                ):
                    tokens.append(token)
                    yield token
            except Exception as exc:
                # HTTPException cannot change the already-sent 200 status here; just log.
                logger.error("Ollama stream error: %s", exc)
            finally:
                # Only persist the conversation turn when the model actually responded.
                # Avoids orphaned user turns that break alternating-role history.
                if tokens:
                    memory.add("user", req.user_text, req.image_b64)
                    assistant_text = "".join(tokens)
                    memory.add("assistant", assistant_text)
                    try:
                        thumb = memory.turns[-2].thumb_b64 if len(memory.turns) >= 2 else None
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
