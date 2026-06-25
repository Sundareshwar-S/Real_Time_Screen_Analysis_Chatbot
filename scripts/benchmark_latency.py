"""Benchmark ScreenChat latency and visual QA accuracy against MLE promotion gates."""

from __future__ import annotations

import argparse
import base64
import io
import json
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = PROJECT_ROOT / "tests" / "fixtures" / "screenshots"

PROMOTION_GATES = {
    "ttft_p95_ms": ("max", 15000),
    "e2e_p95_ms": ("max", 45000),
    "visual_qa_accuracy": ("min", 0.90),
}


@dataclass
class EvalCase:
    name: str
    question: str
    expected_keywords: tuple[str, ...]
    color: tuple[int, int, int] | None = None
    reject_keywords: tuple[str, ...] = ()
    fixture_name: str | None = None


EVAL_CASES = (
    EvalCase("orange_fruit", "What fruit is shown?", ("orange",), (230, 120, 30)),
    EvalCase("blue_sky", "What color dominates this image?", ("blue",), (70, 130, 220)),
    EvalCase("green_field", "Describe the main color.", ("green",), (60, 160, 80)),
    EvalCase("red_stop", "What color is this?", ("red",), (200, 40, 40)),
    EvalCase("yellow_sun", "What color do you see?", ("yellow",), (240, 210, 50)),
    EvalCase(
        "single_cat",
        "How many distinct photos or images are visible in this picture?",
        ("one", "single", "1"),
        reject_keywords=("two photos", "top photo", "bottom photo", "second photo"),
        fixture_name="single_cat.jpg",
    ),
)


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, int(len(ordered) * 0.95) - 1)
    return ordered[idx]


def _ensure_fixtures() -> dict[str, Path]:
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for case in EVAL_CASES:
        if case.fixture_name:
            path = FIXTURES_DIR / case.fixture_name
        else:
            path = FIXTURES_DIR / f"{case.name}.png"
        if not path.exists():
            if case.color is None:
                raise FileNotFoundError(
                    f"Missing fixture for {case.name}: expected {path}. "
                    "Add the image under tests/fixtures/screenshots/."
                )
            img = Image.new("RGB", (640, 480), color=case.color)
            img.save(path, format="PNG")
        paths[case.name] = path
    return paths


def _case_passes(case: EvalCase, text: str) -> bool:
    lower = text.lower()
    if case.reject_keywords and any(kw in lower for kw in case.reject_keywords):
        return False
    return any(kw in lower for kw in case.expected_keywords)


def _encode_image(path: Path) -> str:
    img = Image.open(path).convert("RGB")
    img.thumbnail((1024, 1024), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _chat_stream(
    client: httpx.Client,
    base_url: str,
    user_text: str,
    image_b64: str | None,
) -> tuple[float | None, float, str]:
    """Return (ttft_ms, e2e_ms, full_text)."""
    payload: dict = {"user_text": user_text}
    if image_b64:
        payload["image_b64"] = image_b64

    start = time.perf_counter()
    ttft_ms: float | None = None
    chunks: list[str] = []

    with client.stream("POST", f"{base_url}/chat", json=payload, timeout=None) as resp:
        resp.raise_for_status()
        for chunk in resp.iter_text():
            if chunk:
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - start) * 1000
                chunks.append(chunk)

    e2e_ms = (time.perf_counter() - start) * 1000
    return ttft_ms, e2e_ms, "".join(chunks)


def _assert_promotion(metrics: dict[str, float]) -> list[str]:
    failures: list[str] = []
    for name, (direction, threshold) in PROMOTION_GATES.items():
        if name not in metrics:
            failures.append(f"missing metric: {name}")
            continue
        value = metrics[name]
        if direction == "max" and value > threshold:
            failures.append(f"{name}={value:.1f} exceeds max {threshold}")
        if direction == "min" and value < threshold:
            failures.append(f"{name}={value:.3f} below min {threshold}")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark ScreenChat latency and visual QA.")
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
        help="FastAPI backend base URL",
    )
    parser.add_argument(
        "--warmup",
        action="store_true",
        help="Send a warmup request before measuring",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print metrics as JSON",
    )
    args = parser.parse_args()

    paths = _ensure_fixtures()

    with httpx.Client() as client:
        health = client.get(f"{args.base_url}/health", timeout=5.0)
        health.raise_for_status()
        health_data = health.json()
        if health_data.get("ollama") != "ready":
            print(
                f"Ollama not ready: {health_data.get('reason', health_data)}",
                file=sys.stderr,
            )
            return 2

        if args.warmup:
            first = EVAL_CASES[0]
            b64 = _encode_image(paths[first.name])
            _chat_stream(client, args.base_url, first.question, b64)

        ttft_samples: list[float] = []
        e2e_samples: list[float] = []
        correct = 0

        for case in EVAL_CASES:
            b64 = _encode_image(paths[case.name])
            ttft, e2e, text = _chat_stream(client, args.base_url, case.question, b64)
            if ttft is not None:
                ttft_samples.append(ttft)
            e2e_samples.append(e2e)

            lower = text.lower()
            if _case_passes(case, text):
                correct += 1
            else:
                reject_note = (
                    f", must not contain {case.reject_keywords}"
                    if case.reject_keywords
                    else ""
                )
                print(
                    f"FAIL {case.name}: expected one of {case.expected_keywords}"
                    f"{reject_note}, got: {text[:120]!r}"
                )

        accuracy = correct / len(EVAL_CASES)
        metrics = {
            "ttft_p95_ms": _p95(ttft_samples),
            "ttft_mean_ms": statistics.mean(ttft_samples) if ttft_samples else 0.0,
            "e2e_p95_ms": _p95(e2e_samples),
            "e2e_mean_ms": statistics.mean(e2e_samples) if e2e_samples else 0.0,
            "visual_qa_accuracy": accuracy,
            "cases": len(EVAL_CASES),
        }

        if args.json:
            print(json.dumps(metrics, indent=2))
        else:
            print("ScreenChat benchmark results")
            for key, value in metrics.items():
                if key == "cases":
                    print(f"  {key}: {value}")
                elif key == "visual_qa_accuracy":
                    print(f"  {key}: {value:.2%}")
                else:
                    print(f"  {key}: {value:.1f} ms")

        failures = _assert_promotion(metrics)
        if failures:
            print("\nPromotion gate failures:")
            for msg in failures:
                print(f"  - {msg}")
            return 1

        print("\nAll promotion gates passed.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
