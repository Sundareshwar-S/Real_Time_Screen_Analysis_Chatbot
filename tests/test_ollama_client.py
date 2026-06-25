"""Tests for backend/ollama_client.py payload construction."""

from backend.ollama_client import build_chat_payload, build_messages


def test_build_chat_payload_includes_performance_options():
    payload = build_chat_payload("hello", None, [], stream=True)

    assert payload["stream"] is True
    assert payload["keep_alive"] == "30m"
    assert payload["options"]["num_ctx"] == 4096
    assert payload["options"]["num_predict"] == 512
    assert payload["options"]["temperature"] == 0.2
    assert payload["messages"][-1]["content"] == "hello"
    assert "images" not in payload["messages"][-1]


def test_build_chat_payload_attaches_single_image():
    payload = build_chat_payload("describe", "abc123", [], stream=True)
    images = payload["messages"][-1]["images"]
    assert images == ["abc123"]
    assert len(images) == 1


def test_build_messages_attaches_exactly_one_image():
    msgs = build_messages("what is in this image", "imgdata", [])
    user_msg = msgs[-1]
    assert user_msg["role"] == "user"
    assert user_msg["images"] == ["imgdata"]
    assert len(user_msg["images"]) == 1
    assert user_msg["content"].startswith("[Single attached image] ")


def test_build_messages_no_images_without_payload():
    msgs = build_messages("follow up", None, [{"role": "user", "content": "hi"}])
    assert "images" not in msgs[-1]
