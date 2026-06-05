"""SQLAlchemy 2.0 + SQLite session store. Table: chat_turns."""
from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from sqlalchemy import DateTime, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

logger = logging.getLogger(__name__)

# Store the DB inside the project's data/ directory (git-ignored at runtime).
_DB_DIR = Path(__file__).resolve().parent.parent / "data"
_DB_URL = f"sqlite:///{_DB_DIR / 'screen_chat.db'}"


class Base(DeclarativeBase):
    pass


class ChatTurn(Base):
    """One row per completed user ↔ assistant exchange."""

    __tablename__ = "chat_turns"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_text: Mapped[str] = mapped_column(Text, nullable=False)
    assistant_text: Mapped[str] = mapped_column(Text, nullable=False)
    screenshot_thumb: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )


# Module-level engine and factory — created lazily on first call to init_db().
_engine = None
_SessionLocal: sessionmaker | None = None


def init_db() -> None:
    """Create the data/ directory and all tables. Safe to call multiple times."""
    global _engine, _SessionLocal
    _DB_DIR.mkdir(parents=True, exist_ok=True)
    _engine = create_engine(_DB_URL, connect_args={"check_same_thread": False})
    Base.metadata.create_all(_engine)
    _SessionLocal = sessionmaker(bind=_engine, expire_on_commit=False)
    logger.info("SQLite store initialised at %s", _DB_URL)


def _get_session() -> Session:
    if _SessionLocal is None:
        raise RuntimeError("init_db() must be called before using the store.")
    return _SessionLocal()


def save_turn(
    user_text: str,
    assistant_text: str,
    screenshot_thumb: Optional[str] = None,
) -> str:
    """Persist a conversation turn and return its UUID."""
    with _get_session() as session:
        turn = ChatTurn(
            user_text=user_text,
            assistant_text=assistant_text,
            screenshot_thumb=screenshot_thumb,
        )
        session.add(turn)
        session.commit()
        return turn.id


def get_recent_turns(limit: int = 50) -> list[ChatTurn]:
    """Return the most recent turns, newest last."""
    with _get_session() as session:
        return (
            session.query(ChatTurn)
            .order_by(ChatTurn.created_at.desc())
            .limit(limit)
            .all()[::-1]  # reverse so caller gets chronological order
        )
