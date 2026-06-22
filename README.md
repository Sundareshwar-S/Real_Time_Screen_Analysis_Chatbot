# Real-Time Screen Analysis Chatbot

A persistent desktop overlay that captures your screen on demand, sends it to a locally-running multimodal LLaMA model via Ollama, and streams the response back — fully offline, zero cloud, complete privacy.

---

## Prerequisites

- Python 3.11+
- [Ollama](https://ollama.com) installed and on `$PATH`
- 8 GB RAM minimum (16 GB recommended for comfortable multitasking)

---

## Setup

```bash
# 1. Clone the repository
git clone <repo-url>
cd Real_Time_Screen_Analysis_Chatbot

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Linux/macOS
# .venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Copy the example env file and review it
cp .env.example .env
```

---

## First Run

```bash
# Start everything (Ollama + FastAPI backend + PyQt6 overlay).
# On first run, start.sh downloads llava:7b into ./models/ automatically (one-time, ~4.7 GB).
./start.sh
```

The script activates the virtualenv automatically if `.venv/` is present, starts Ollama with models stored in `./models/`, waits for the backend to become healthy, then launches the overlay. Subsequent starts reuse the same project-local model — no re-download.

If auto-pull fails (e.g. offline), pull manually once:

```bash
OLLAMA_MODELS="$(pwd)/models" ollama pull llava:7b
```

---

## Global Hotkey (Linux)

The `Ctrl+Shift+V` capture hotkey requires read access to `/dev/input/*`. On Linux this means running as root:

```bash
sudo ./start.sh
```

`start.sh` starts the **UI as your normal user** (with your Wayland/DBus session) even when invoked via `sudo`, so screen capture still works. You should see:

`[start.sh] Inherited display env from user: …`

Without root the hotkey silently degrades — the app still launches and the **tray menu → Capture & Ask** option works without any elevated permissions.

### Wayland (GNOME) screen capture

On Wayland, `mss` (X11) often returns a black image. ScreenChat uses **xdg-desktop-portal** (`gdbus`) and saves a screenshot under `~/Pictures/Screenshot-*.png`. Prefer:

```bash
./start.sh
```

If capture fails, confirm `echo $DBUS_SESSION_BUS_ADDRESS` is set in your desktop session.

---

## Pre-flight Verification Checklist

Run these checks bottom-up before launching the full application. Only proceed to the next step after the current one passes.

```bash
# 1. Confirm the model is visible to Ollama
export OLLAMA_MODELS=$(pwd)/models
ollama list
# Expected: llava:7b   <hash>   4.7 GB   ...

# 2. Test vision manually with a real screenshot
scrot test.png                   # Linux (apt install scrot)
# screencapture test.png         # macOS
ollama run llava:7b "What do you see in this image?" test.png
# Expected: Ollama prints "Added image 'test.png'" then describes the screen

# 3. Start the backend and test the API directly
uvicorn backend.main:app --host 127.0.0.1 --port 8000 &
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"user_text": "hello"}'
# Expected: streaming text response

# 4. Check session persistence
curl http://localhost:8000/history
# Expected: JSON array (empty [] on first run)

# 5. Only then launch the full UI
python -m ui.main
```

> **Rule:** If `ollama run llava:7b ... test.png` does not describe the screenshot, no amount of Python code will fix it. Fix the model layer first.

---

## Using the Overlay

| Action | How |
|---|---|
| Capture screen + open overlay | `Ctrl+Shift+V` (requires sudo on Linux) or tray → **Capture & Ask** |
| Crop after capture | Drag a region, then **Apply Crop** (requires a selection). **Use Full Screen** or Esc skips crop. |
| Ask a question | Type in the input box and press Enter or click Send |
| Follow-up (no new capture) | Just type — the backend remembers the last 10 turns |
| Move the overlay | Click-drag anywhere on the panel |
| Hide overlay | Click ✕ or press Escape — app stays in tray |
| Quit | Right-click tray icon → **Quit** |

Image quality for capture and crop is controlled via `.env`: `CAPTURE_JPEG_QUALITY` (default 85), `CAPTURE_MAX_WIDTH`, and `CAPTURE_MAX_HEIGHT` (default 1024). Cropping happens on the full-resolution screenshot before JPEG encoding.

---

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/chat` | POST | Stream LLM tokens. Body: `{ "user_text": "...", "image_b64": "..." }` |
| `/health` | GET | Probe Ollama reachability and model readiness. Returns `{ "ollama": "ready" \| "not_ready" \| "unreachable", "reason": "..." }` |
| `/history` | GET | Recent persisted turns. Query param: `?limit=N` (default 20, max 200) |

---

## Project Structure

```
Real_Time_Screen_Analysis_Chatbot/
├── backend/
│   ├── main.py          ← FastAPI app. POST /chat, GET /health, GET /history.
│   ├── ollama_client.py ← Ollama streaming client.
│   ├── schemas.py       ← Pydantic request/response models.
│   ├── config.py        ← Env-based settings.
│   └── prompt.py        ← System prompt template.
├── capture/
│   └── engine.py        ← mss screen capture → JPEG 85% → base64.
├── memory/
│   └── manager.py       ← ScreenMemory: sliding window k=10, text-only history.
├── db/
│   └── store.py         ← SQLAlchemy 2.0 + SQLite. Table: chat_turns.
├── ui/
│   ├── config.py        ← UI config: CHAT_URL, HEALTH_URL from .env.
│   ├── overlay.py       ← ChatOverlay (frameless) + StreamWorker (QThread).
│   ├── tray.py          ← TrayManager (QSystemTrayIcon) + HotkeyBridge.
│   └── main.py          ← Entry point: health check, hotkey, app.exec().
├── models/
│   ├── blobs/           ← Ollama model weights (git-ignored)
│   └── manifests/       ← Ollama model manifests (git-ignored)
├── data/                ← screen_chat.db at runtime (git-ignored)
├── tests/
│   ├── conftest.py
│   ├── test_capture.py
│   ├── test_memory.py
│   ├── test_backend.py
│   └── test_db.py       ← SQLite persistence tests.
├── screen_chat.spec     ← PyInstaller onedir spec.
├── build.sh             ← One-command PyInstaller build.
├── start.sh             ← Full-stack launcher (Ollama + uvicorn + Qt UI).
├── .env                 ← Local env vars (never committed)
├── .env.example         ← Safe template to commit
├── requirements.txt
└── README.md
```

---

## Building a Standalone Binary

```bash
pip install pyinstaller
./build.sh
# Output: dist/ScreenChat/ScreenChat
```

The `dist/ScreenChat/` folder can be copied to any machine. Users must still have Ollama installed and the backend running separately — model weights are too large to bundle.

```bash
# On the target machine
export OLLAMA_MODELS=/path/to/models
ollama serve &
uvicorn backend.main:app --host 127.0.0.1 --port 8000 &
./dist/ScreenChat/ScreenChat
```

---

## Switching Models (Zero Code Change)

To upgrade the vision model, change a single line in `.env`:

```bash
OLLAMA_MODEL=llama3.2-vision:11b
```

Then pull the new model:

```bash
export OLLAMA_MODELS=$(pwd)/models
ollama pull llama3.2-vision:11b
```

No other code changes are needed. The FastAPI backend reads `OLLAMA_MODEL` at startup via `os.getenv()`.

| Model | VRAM | CPU? | Role |
|---|---|---|---|
| `llava:7b` | 4–6 GB | Yes | MVP — start here |
| `llama3.2-vision:11b` | 8–10 GB | Slow | Upgrade (dedicated GPU) |
| `llama4:scout` (INT4) | 20 GB | No | H100/4090 users |

---

## Running Tests

```bash
source .venv/bin/activate
pytest tests/ -q
```

## Latency Benchmark

After `./start.sh` is running with a pulled vision model:

```bash
python scripts/benchmark_latency.py --warmup
```

Promotion gates (MLE): TTFT p95 ≤ 15s, end-to-end p95 ≤ 45s, visual QA accuracy ≥ 90% (CPU, warm model).
