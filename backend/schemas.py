"""Pydantic request/response schemas for the FastAPI app."""

import base64
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, field_validator


class ChatRequest(BaseModel):
    user_text: str
    image_b64: Optional[str] = None

    @field_validator("user_text")
    @classmethod
    def user_text_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("user_text must not be empty")
        return v

    @field_validator("image_b64")
    @classmethod
    def image_b64_valid(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        try:
            base64.b64decode(v, validate=True)
        except Exception:
            raise ValueError("image_b64 is not valid base64")
        return v


class HealthResponse(BaseModel):
    status: str
    ollama: str
    model: str
    reason: Optional[str] = None


class HistoryTurnResponse(BaseModel):
    id: str
    user_text: str
    assistant_text: str
    has_screenshot: bool
    created_at: datetime
