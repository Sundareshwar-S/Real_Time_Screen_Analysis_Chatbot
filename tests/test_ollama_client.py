"""Tests for backend/ollama_client.py payload construction."""

from backend.ollama_client import build_chat_payload


def test_build_chat_payload_includes_performance_options():
    payload = build_chat_payload("hello", None, [], stream=True)

    assert payload["stream"] is True
    assert payload["keep_alive"] == "30m"
    assert payload["options"]["num_ctx"] == 4096
    assert payload["options"]["num_predict"] == 512
    assert payload["options"]["temperature"] == 0.2
    assert payload["messages"][-1]["content"] == "hello"
    assert "images" not in payload["messages"][-1]


def test_build_chat_payload_attaches_image():
    payload = build_chat_payload("describe", "abc123", [], stream=True)
    assert payload["messages"][-1]["images"] == ["abc123"]
