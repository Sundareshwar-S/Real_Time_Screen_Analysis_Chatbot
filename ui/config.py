"""UI configuration — reads FASTAPI_HOST / FASTAPI_PORT from .env."""
import os

from dotenv import load_dotenv

load_dotenv()

_host: str = os.getenv("FASTAPI_HOST", "127.0.0.1")
_port: int = int(os.getenv("FASTAPI_PORT", "8000"))

CHAT_URL: str = f"http://{_host}:{_port}/chat"
HEALTH_URL: str = f"http://{_host}:{_port}/health"
HISTORY_URL: str = f"http://{_host}:{_port}/history"

OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3.2-vision:11b")
