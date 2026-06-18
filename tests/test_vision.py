"""Tests for ui/vision.py smart image resend logic."""

from ui.vision import needs_vision_context, should_send_image


def test_first_turn_always_sends_image():
    assert should_send_image(
        "what is this",
        has_image=True,
        image_sent_for_capture=False,
    )


def test_follow_up_without_vision_keywords_skips_image():
    assert not should_send_image(
        "tell me more",
        has_image=True,
        image_sent_for_capture=True,
    )


def test_follow_up_with_vision_keywords_sends_image():
    assert should_send_image(
        "what color is the button on screen",
        has_image=True,
        image_sent_for_capture=True,
    )


def test_no_image_available():
    assert not should_send_image(
        "hello",
        has_image=False,
        image_sent_for_capture=False,
    )


def test_needs_vision_context_keywords():
    assert needs_vision_context("click the submit button")
    assert not needs_vision_context("summarize your last answer")
