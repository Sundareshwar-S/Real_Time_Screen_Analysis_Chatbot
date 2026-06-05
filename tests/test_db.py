"""Tests for db/store.py — SQLite session persistence."""
from __future__ import annotations

import importlib
from pathlib import Path
from typing import Generator

import pytest

import db.store as store_module
from db.store import ChatTurn, get_recent_turns, init_db, save_turn


@pytest.fixture(autouse=True)
def isolated_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[None, None, None]:
    """Redirect the DB to a temp file and reset module-level state between tests."""
    db_path = tmp_path / "test_screen_chat.db"
    monkeypatch.setattr(store_module, "_DB_DIR", tmp_path)
    monkeypatch.setattr(store_module, "_DB_URL", f"sqlite:///{db_path}")
    monkeypatch.setattr(store_module, "_engine", None)
    monkeypatch.setattr(store_module, "_SessionLocal", None)
    init_db()
    yield
    # Dispose engine to close all SQLite file handles cleanly.
    if store_module._engine is not None:
        store_module._engine.dispose()


class TestInitDb:
    def test_creates_db_file(self, tmp_path: Path) -> None:
        assert (tmp_path / "test_screen_chat.db").exists()

    def test_idempotent(self) -> None:
        """Calling init_db() twice must not raise or corrupt the schema."""
        init_db()
        init_db()
        assert get_recent_turns() == []


class TestSaveTurn:
    def test_returns_uuid_string(self) -> None:
        turn_id = save_turn("hello", "world")
        assert isinstance(turn_id, str)
        assert len(turn_id) == 36  # uuid4 canonical form

    def test_round_trip_text(self) -> None:
        save_turn("what is this?", "It is a test.")
        turns = get_recent_turns()
        assert len(turns) == 1
        assert turns[0].user_text == "what is this?"
        assert turns[0].assistant_text == "It is a test."

    def test_screenshot_thumb_stored(self) -> None:
        save_turn("explain screen", "some answer", screenshot_thumb="dGVzdA==")
        turns = get_recent_turns()
        assert turns[0].screenshot_thumb == "dGVzdA=="

    def test_screenshot_thumb_optional(self) -> None:
        save_turn("text only", "reply")
        turns = get_recent_turns()
        assert turns[0].screenshot_thumb is None

    def test_created_at_set(self) -> None:
        save_turn("u", "a")
        turns = get_recent_turns()
        assert turns[0].created_at is not None

    def test_multiple_turns_persisted(self) -> None:
        for i in range(5):
            save_turn(f"user {i}", f"assistant {i}")
        turns = get_recent_turns()
        assert len(turns) == 5


class TestGetRecentTurns:
    def test_empty_returns_empty_list(self) -> None:
        assert get_recent_turns() == []

    def test_chronological_order(self) -> None:
        save_turn("first", "a1")
        save_turn("second", "a2")
        turns = get_recent_turns()
        assert turns[0].user_text == "first"
        assert turns[1].user_text == "second"

    def test_limit_respected(self) -> None:
        for i in range(10):
            save_turn(f"u{i}", f"a{i}")
        turns = get_recent_turns(limit=3)
        assert len(turns) == 3
        # Should return the 3 *newest*, in chronological order.
        assert turns[-1].user_text == "u9"

    def test_default_limit_50(self) -> None:
        for i in range(60):
            save_turn(f"u{i}", f"a{i}")
        turns = get_recent_turns()
        assert len(turns) == 50


class TestSaveTurnBeforeInit:
    def test_raises_before_init(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(store_module, "_SessionLocal", None)
        with pytest.raises(RuntimeError, match="init_db"):
            save_turn("x", "y")
