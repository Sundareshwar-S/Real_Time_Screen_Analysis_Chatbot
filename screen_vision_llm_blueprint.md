# Screen-Aware LLM Chatbot — Production Technical Blueprint

**Concept in one sentence:** A persistent desktop overlay that captures your screen on demand, encodes it as an image, sends it alongside your typed message to a locally-running multimodal LLaMA model, and streams the response back — like Google Lens but fully conversational and 100% offline.

---

## SYSTEM ARCHITECTURE OVERVIEW

```
[User's Desktop — Running apps, browser, documents — the live screen]
        ↓
[Layer 1 — Screen Capture Engine]
  Hotkey triggers mss/DXcam snapshot → PIL Image → resize to 1024px width
  JPEG compress (85%) → base64 encode → ready for API payload
        ↓
[Layer 2 — FastAPI Backend  (localhost:8000)]
  POST /chat  receives { image_b64, user_text, history[] }
  Injects system prompt + conversation memory into Ollama payload
  StreamingResponse → token-by-token SSE back to UI
        ↓
[Layer 3 — Ollama Inference Server  (localhost:11434)]
  MVP Model: llava:7b  (upgrade path: llama3.2-vision:11b → llama4:scout)
  Model files stored inside project at ./models/  via OLLAMA_MODELS env var
  Receives multimodal prompt: [image tokens] + [text tokens] → generates response
  Streams output tokens at /api/chat  with stream: true
  Hardware-agnostic: Ollama auto-selects CUDA / ROCm / CPU — no code changes
        ↓
[Layer 4 — Conversation Memory Manager]
  ConversationBufferWindowMemory (k=10 turns)
  Stores text + screenshot thumbnail per turn
  On overflow: summarise old turns → compress into single summary message
        ↓
[Layer 5 — PyQt6 Desktop Overlay  (always-on-top window)]
  Frameless window · system tray icon · hotkey: Ctrl+Shift+V to trigger capture
  Chat bubble UI: shows screenshot thumbnail + streamed response in real time
  Text input box → sends to FastAPI → renders tokens as they arrive via SSE
        ↓
[Layer 6 — Optional Persistence (SQLite)]
  Stores session history, screenshots (thumbnails), LLM responses for future lookup

All communication stays on localhost — zero internet, full privacy.
```

---

## SECTION 1 — STEP-BY-STEP DEVELOPMENT PLAN

### Phase 0: Environment Setup (Day 1–2)

The foundational toolchain before any code is written.

**Install Ollama** — the "Docker for AI models" that handles local LLM inference. Ollama gives you a fully local LLM inference server with a clean HTTP API, and combined with FastAPI forms a production-grade AI backend that runs entirely on your own hardware — no cloud API keys, no per-token billing, no data leaving your network.

```bash
# Install Ollama (Linux/Mac)
curl -fsSL https://ollama.com/install.sh | sh

# Create the local model directory inside your project
mkdir -p models

# Point Ollama at the project-local model store (keeps models portable with the project)
export OLLAMA_MODELS=$(pwd)/models

# Start Ollama server
ollama serve &

# Pull the MVP vision model — runs on CPU, integrated GPU, and dedicated GPU
ollama pull llava:7b

# Verify — capture a test screenshot first, then run
scrot test.png  # Linux; use Snipping Tool on Windows
ollama run llava:7b "What do you see in this image?" test.png
```

> **Why `llava:7b` for MVP?** It runs on CPU-only machines, works on integrated GPUs, fits in 8 GB RAM, and supports full image/screenshot understanding. Switch to `llama3.2-vision:11b` later when you have a dedicated GPU. No code changes needed — only the model name changes.

> **Why `OLLAMA_MODELS=$(pwd)/models`?** The entire model is stored inside your project folder. Copy the folder to any other machine, set the same env var, and the model works immediately — no re-downloading.

**Python environment:**

```bash
python -m venv .venv && source .venv/bin/activate
pip install fastapi uvicorn httpx pillow mss pyqt6 \
            langchain langchain-community pystray \
            keyboard python-dotenv sqlalchemy aiofiles
```

---

### Phase 1: Screen Capture Engine (Day 3–4)

This is the core of your "Google Circle" analogy — the thing that "looks" at your screen.

DXcam is a high-performance Python screenshot and capture library for Windows based on the Desktop Duplication API, designed for low-latency, high-FPS capture pipelines, with seamless integration for AI agent and computer vision use cases. On Linux/Mac, `mss` is the correct choice.

```python
# capture_engine.py
import mss
import base64
from PIL import Image
import io

class ScreenCapture:
    def capture_and_encode(self, region=None) -> str:
        """
        Capture full screen or a region, resize, compress, return base64.
        region = {"top": 0, "left": 0, "width": 1920, "height": 1080}
        """
        with mss.mss() as sct:
            monitor = region or sct.monitors[1]  # primary monitor
            raw = sct.grab(monitor)

        img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")

        # Resize: keep aspect ratio, max 1024px wide (reduces token count)
        img.thumbnail((1024, 1024), Image.LANCZOS)

        # JPEG-compress at quality 85 (good balance of size vs clarity)
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=85)
        return base64.b64encode(buffer.getvalue()).decode("utf-8")
```

**Key engineering decisions:**

- Resize to 1024px max width — each image you process injects hundreds of visual tokens into the KV cache, inflating memory at inference time in a way that scales with image count rather than sequence length, so limiting max image resolution reduces visual token count per image significantly.
- JPEG at 85% — sharp enough for text/UI, much smaller than PNG.
- Region-based capture — lets you implement a "circle to select" feature later by just changing the region dictionary.

---

### Phase 2: FastAPI Backend (Day 5–7)

The `/api/generate` and `/api/chat` endpoints in Ollama support streaming: when you set `"stream": true`, Ollama sends a sequence of newline-delimited JSON objects, one per token, instead of waiting until generation is complete.

```python
# backend/main.py
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import httpx, json, os
from typing import List, Optional

app = FastAPI()

# Change this env var to switch models without touching any other code
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llava:7b")

class ChatRequest(BaseModel):
    image_b64: Optional[str] = None   # base64-encoded JPEG
    user_text: str
    history: List[dict] = []           # [{role, content}, ...]

SYSTEM_PROMPT = """You are a desktop assistant. You have been shown a screenshot 
of the user's current screen. Answer questions about what you see precisely and 
concisely. If asked to help with something visible on screen, give actionable 
step-by-step guidance based on what is actually displayed."""

@app.post("/chat")
async def chat(req: ChatRequest):
    messages = build_messages(req)

    async def stream_tokens():
        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream("POST",
                "http://localhost:11434/api/chat",
                json={"model": OLLAMA_MODEL,
                      "messages": messages,
                      "stream": True}
            ) as resp:
                async for line in resp.aiter_lines():
                    if line.strip():
                        data = json.loads(line)
                        token = data.get("message", {}).get("content", "")
                        if token:
                            yield token

    return StreamingResponse(stream_tokens(), media_type="text/plain")

def build_messages(req: ChatRequest) -> list:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    msgs.extend(req.history[-10:])  # sliding window: last 10 turns only

    user_content = []
    if req.image_b64:
        user_content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{req.image_b64}"}
        })
    user_content.append({"type": "text", "text": req.user_text})

    msgs.append({"role": "user", "content": user_content})
    return msgs
```

Run it with: `uvicorn backend.main:app --host 127.0.0.1 --port 8000`

---

### Phase 3: Conversation Memory (Day 8–9)

Conversation Buffer Window Memory in LangChain stores only the most recent exchanges instead of the full dialogue history, functioning like a sliding window that holds a fixed number of turns — this prevents token overload and keeps interactions efficient.

For this use case a **custom memory layer** is needed that also stores screenshot thumbnails alongside text, so the LLM can understand references like "the thing you showed me two messages ago."

```python
# memory/manager.py
from dataclasses import dataclass, field
from typing import List, Optional
import base64
from PIL import Image
import io

@dataclass
class Turn:
    role: str           # "user" or "assistant"
    text: str
    thumb_b64: Optional[str] = None  # tiny 256px thumbnail for reference

class ScreenMemory:
    def __init__(self, window_size: int = 10):
        self.turns: List[Turn] = []
        self.k = window_size

    def add(self, role: str, text: str, image_b64: str = None):
        thumb = self._make_thumb(image_b64) if image_b64 else None
        self.turns.append(Turn(role=role, text=text, thumb_b64=thumb))
        if len(self.turns) > self.k * 2:
            self.turns = self.turns[-(self.k * 2):]  # prune oldest

    def to_ollama_history(self) -> List[dict]:
        """Convert memory to Ollama-compatible messages list."""
        result = []
        for t in self.turns[-self.k:]:
            if t.role == "user" and t.thumb_b64:
                result.append({"role": "user", "content": [
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/jpeg;base64,{t.thumb_b64}"}},
                    {"type": "text", "text": t.text}
                ]})
            else:
                result.append({"role": t.role, "content": t.text})
        return result

    def _make_thumb(self, b64: str) -> str:
        raw = base64.b64decode(b64)
        img = Image.open(io.BytesIO(raw))
        img.thumbnail((256, 256))
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=60)
        return base64.b64encode(buf.getvalue()).decode()
```

---

### Phase 4: PyQt6 Desktop Overlay UI (Day 10–14)

PyQt6's `QSystemTrayIcon` enables cross-platform system tray applications on Windows and menu bar applications on macOS, providing quick access functions without opening the full window.

The UI is a **frameless, always-on-top chat window** that pops on hotkey press, similar to Spotlight or Raycast.

```python
# ui/overlay.py
from PyQt6.QtWidgets import (QApplication, QWidget, QVBoxLayout,
                              QTextEdit, QLineEdit, QLabel, QSystemTrayIcon, QMenu)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QIcon, QKeySequence, QShortcut
import httpx, keyboard

class StreamWorker(QThread):
    token_received = pyqtSignal(str)
    done = pyqtSignal()

    def __init__(self, image_b64, user_text, history):
        super().__init__()
        self.image_b64 = image_b64
        self.user_text = user_text
        self.history = history

    def run(self):
        with httpx.Client(timeout=None) as client:
            with client.stream("POST", "http://localhost:8000/chat",
                json={"image_b64": self.image_b64,
                      "user_text": self.user_text,
                      "history": self.history}) as resp:
                for chunk in resp.iter_text():
                    self.token_received.emit(chunk)
        self.done.emit()

class ChatOverlay(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint |
                            Qt.WindowType.WindowStaysOnTopHint |
                            Qt.WindowType.Tool)
        self.setFixedWidth(500)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self._build_ui()
        self._setup_hotkey()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        self.screenshot_label = QLabel("No screenshot yet")
        self.chat_display = QTextEdit()
        self.chat_display.setReadOnly(True)
        self.input_box = QLineEdit()
        self.input_box.setPlaceholderText("Ask about your screen…")
        self.input_box.returnPressed.connect(self._on_send)
        layout.addWidget(self.screenshot_label)
        layout.addWidget(self.chat_display)
        layout.addWidget(self.input_box)

    def _setup_hotkey(self):
        # Global hotkey: Ctrl+Shift+V captures screen and shows overlay
        keyboard.add_hotkey("ctrl+shift+v", self._on_capture)

    def _on_capture(self):
        from capture_engine import ScreenCapture
        self.current_b64 = ScreenCapture().capture_and_encode()
        self.screenshot_label.setText("📸 Screen captured — ask your question")
        self.show()
        self.input_box.setFocus()

    def _on_send(self):
        text = self.input_box.text().strip()
        if not text:
            return
        self.input_box.clear()
        self.chat_display.append(f"You: {text}\n")
        self.worker = StreamWorker(self.current_b64, text, [])
        self.worker.token_received.connect(
            lambda tok: self.chat_display.insertPlainText(tok))
        self.worker.done.connect(
            lambda: self.chat_display.append("\n"))
        self.worker.start()
```

---

### Phase 5: SQLite Persistence (Day 15)

```python
# db/session_store.py
from sqlalchemy import create_engine, Column, String, Text, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker
from datetime import datetime
import uuid

Base = declarative_base()

class Session(Base):
    __tablename__ = "sessions"
    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    user_text = Column(Text)
    assistant_text = Column(Text)
    screenshot_thumb = Column(Text)  # base64 thumbnail
    created_at = Column(DateTime, default=datetime.utcnow)

engine = create_engine("sqlite:///screen_chat.db")
Base.metadata.create_all(engine)
SessionLocal = sessionmaker(bind=engine)
```

---

### Phase 6: System Integration & Packaging (Day 16–20)

Bundle everything into a single startup script:

```bash
#!/bin/bash
# start.sh

# Point Ollama at the project-local model folder (portability)
export OLLAMA_MODELS="$(pwd)/models"

# Optional: override the model without touching Python code
# export OLLAMA_MODEL="llama3.2-vision:11b"

ollama serve &
uvicorn backend.main:app --host 127.0.0.1 --port 8000 &
python ui/main.py
```

> On a new machine: copy the project folder, run `./start.sh` — Ollama finds the model in `./models/` automatically. No re-downloading.

Use `PyInstaller` to build a standalone `.exe`/`.app`:

```bash
pyinstaller --onefile --windowed --name "ScreenChat" ui/main.py
```

---

## SECTION 2 — COMPUTE ARCHITECTURE & INFRASTRUCTURE

### Model Selection Matrix

The application is hardware-agnostic by design. The model name is the only thing that changes between hardware tiers — Ollama handles GPU detection and acceleration automatically (CUDA → ROCm → CPU, in that priority order).

| Model | VRAM Required | Runs on CPU? | Quality | Speed | Role |
|---|---|---|---|---|---|
| `llava:7b` | 4–6 GB | ✅ Yes | Good | Fast | **MVP — start here** |
| `llama3.2-vision:11b` | 8–10 GB | ✅ Slow | Better | Medium | Upgrade (dedicated GPU) |
| `llama3.2-vision:90b` | 60+ GB | ❌ No | Excellent | Slow | Multi-GPU server only |
| `llama4:scout` (MoE INT4) | 20 GB | ❌ No | Best-in-class | Medium | H100/4090 users |

**Upgrade path (no code changes — only model name):**
```
llava:7b  →  llama3.2-vision:11b  →  llama4:scout
```
Switch by changing the `OLLAMA_MODEL` env var in `start.sh` or `.env`.

---

### Hardware Tiers

**Tier 0 — CPU-only / integrated GPU (any laptop, no NVIDIA GPU):**
- GPU: None required — Intel/AMD integrated graphics or pure CPU
- RAM: 8 GB minimum, 16 GB recommended
- Model: `llava:7b` — Ollama auto-detects and runs on CPU
- Expected latency: ~10–20 seconds first token — usable for non-real-time queries
- Set: `OLLAMA_NUM_GPU=0` to force CPU if needed

**Tier 1 — Consumer laptop with dedicated GPU:**
- GPU: NVIDIA RTX 3060 (12 GB VRAM) or RTX 4060
- RAM: 16 GB system RAM
- Model: `llava:7b` (fast) or `llama3.2-vision:11b` (better quality)
- Expected latency: ~2–4 seconds first token

**Tier 2 — Recommended workstation:**
- GPU: RTX 4080 / 4090 (16–24 GB VRAM)
- RAM: 32 GB
- Model: `llama3.2-vision:11b` — sub-1-second first token
- Can also run `llama4:scout` at INT4 quantization

**Tier 3 — Power user (H100 or multi-GPU):**
- Llama 4 Scout is a 109B-parameter model optimized for a single NVIDIA H100 GPU, while Llama 4 Maverick is a 400B-parameter model that delivers high-performance image and text understanding, and both can achieve over 40K output tokens per second on NVIDIA Blackwell B200 GPUs.

---

### Quantization Strategy

The most effective levers are: (1) quantize to INT8 or INT4 for a 50–75% weight reduction with minimal quality loss, (2) limit max image resolution via model config to reduce visual token count per image, (3) cap max-model-len to restrict KV cache allocation.

```bash
# Ollama automatically quantizes — pull the Q4_K_M variant
ollama pull llama3.2-vision:11b-instruct-q4_K_M
```

---

### Full Data Flow

```
[Ctrl+Shift+V hotkey]
        ↓
[mss.grab() → PIL → resize 1024px → JPEG 85% → base64]   ~50-100ms
        ↓
[POST http://localhost:8000/chat  payload ~200KB]
        ↓
[FastAPI: inject system prompt + memory window (k=10)]
        ↓
[POST http://localhost:11434/api/chat  stream:true  model:llava:7b]
        ↓
[Ollama: auto-selects CUDA/ROCm/CPU → llava:7b tokenises image+text → generates]   ~2-20s TTFT
        ↓
[SSE token stream → FastAPI StreamingResponse → httpx.stream()]
        ↓
[PyQt6 QThread: token_received signal → insertPlainText() in UI]
        ↓
[User reads response in real-time as tokens arrive]
```

---

### Port & Process Map

| Process | Port | Protocol | Notes |
|---|---|---|---|
| Ollama inference | 11434 | HTTP REST + SSE | Manages GPU, model loading |
| FastAPI backend | 8000 | HTTP REST + SSE | Prompt assembly, memory, routing |
| PyQt6 UI | — | in-process | Talks to FastAPI via httpx |
| SQLite | — | file | `screen_chat.db` local file |

All communication is **localhost only** — no firewall rules needed, no internet required.

---

### Image Tokenization Under the Hood

Llama 4 applies a dynamic image transformation strategy that divides the input image into 336×336 pixel tiles, and a global tile (created by resizing the entire input image to 336×336 pixels) is appended after the local tiles to provide a global view. Patch tokens represent subsets of the input image, and larger images have more patch tokens in the prompt. This is why resizing your screenshot before sending is critical: a full 4K screenshot would produce 100+ tiles and blow your context window.

---

## SECTION 3 — RECOMMENDED PROJECT STRUCTURE

```
screen_chat/
├── backend/
│   ├── main.py          # FastAPI app
│   └── prompt.py        # system prompt templates
├── capture/
│   └── engine.py        # mss/DXcam wrapper
├── memory/
│   └── manager.py       # ScreenMemory class
├── db/
│   └── store.py         # SQLAlchemy + SQLite
├── ui/
│   ├── overlay.py       # PyQt6 ChatOverlay
│   └── tray.py          # QSystemTrayIcon
├── models/              # LOCAL model storage — travels with the project
│   ├── blobs/           # raw model weight files
│   └── manifests/       # Ollama model metadata
├── start.sh             # boots Ollama + uvicorn + Qt
├── .env                 # OLLAMA_MODEL=llava:7b
└── requirements.txt
```

> **Portability note:** The `models/` folder is populated once via `ollama pull llava:7b` (with `OLLAMA_MODELS` set). After that, the entire `screen_chat/` directory — including model weights — can be copied to any machine and run immediately with `./start.sh`.

---

## SECTION 4 — FEATURE ROADMAP (Post-MVP)

**V1.0 — MVP (current plan):** `llava:7b` via Ollama, full-screen capture on hotkey, PyQt6 chat overlay, FastAPI streaming backend, SQLite session history.

**V1.1 — Region select:** Instead of full screen, draw a selection rectangle like Google Lens — intercept mouse drag coordinates and pass as `region` dict to `mss.grab()`.

**V1.2 — OCR augmentation:** Run Tesseract on the captured image before sending to LLaVA — extract all visible text as a string and inject it into the prompt. This doubles accuracy on text-heavy screens.

**V1.3 — Model upgrade:** Swap `llava:7b` → `llama3.2-vision:11b` for users with a dedicated GPU. Change only the `OLLAMA_MODEL` value in `.env` — zero code changes.

**V1.4 — Action suggestions:** Have the model return structured JSON `{"action": "open_url", "url": "..."}` alongside the chat response, then have the Qt layer execute it — essentially building a lightweight agent that can act on your desktop.

**V1.5 — Voice input:** Add `whisper.cpp` (via `pywhisper`) for speech-to-text, replacing the text input box entirely.

**V2.0 — Full upgrade:** `llama4:scout` for 10M token context — the model will remember every screenshot from an entire work session without truncation.

---

## SECTION 5 — PORTABILITY & HARDWARE-AGNOSTIC STRATEGY

This section documents how the project is designed to run on any machine — from a CPU-only laptop to an RTX 4090 workstation — without any code changes.

### The Core Principle

The application layer never detects hardware. It always calls Ollama with a model name string, and Ollama handles everything underneath:

```
Application code  →  POST /api/chat  { "model": "llava:7b" }
                             ↓
                         Ollama
                             ↓
              ┌──────────────────────────┐
              │  RTX GPU  →  CUDA        │
              │  AMD GPU  →  ROCm        │
              │  Intel GPU → (if avail)  │
              │  No GPU   →  CPU         │
              └──────────────────────────┘
```

No `if torch.cuda.is_available()` checks. No hardware-specific branches. Ollama is the abstraction layer.

### Local Model Storage

By setting `OLLAMA_MODELS` to a folder inside the project, the model travels with the code:

```bash
export OLLAMA_MODELS="$(pwd)/models"
ollama pull llava:7b
```

After pulling, `models/` contains:
```
models/
├── blobs/       # raw weight shards (~4 GB for llava:7b Q4)
└── manifests/   # model metadata and layer pointers
```

### Portability Workflow

```
Machine A (development laptop)
  └── ollama pull llava:7b   [model saved to ./models/]
          ↓
    Copy entire project folder
          ↓
Machine B (friend's RTX laptop / office workstation)
  └── ./start.sh
        → export OLLAMA_MODELS=$(pwd)/models
        → ollama serve          [finds model in ./models/ instantly]
        → uvicorn ...
        → python ui/main.py
          ↓
    Faster inference automatically (GPU detected by Ollama)
    Zero re-downloading. Zero code changes.
```

### Pre-flight Verification Checklist

Before running the full application on any new machine, verify the stack bottom-up:

```bash
# 1. Confirm model is visible to Ollama
export OLLAMA_MODELS=$(pwd)/models
ollama list
# Expected: llava:7b   <hash>   4.7 GB   ...

# 2. Test vision manually with a real screenshot
scrot test.png          # Linux
# screencapture test.png  # macOS
# (Use Snipping Tool on Windows and save as test.png)
ollama run llava:7b "What do you see in this image?" test.png
# Expected: Ollama prints "Added image 'test.png'" then describes it

# 3. Start the backend and test the API directly
uvicorn backend.main:app --host 127.0.0.1 --port 8000 &
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"user_text": "hello", "history": []}'
# Expected: streaming text response

# 4. Only then launch the full UI
python ui/main.py
```

> **Rule:** Only proceed to the next layer after the current one passes. If `ollama run llava:7b ... test.png` does not describe the screenshot, no amount of Python code will fix it.

### Switching Models (Zero Code Change)

To upgrade the model on any machine:

```bash
# In .env or start.sh — this is the ONLY line that ever changes
export OLLAMA_MODEL="llama3.2-vision:11b"

# Pull the new model into the local store
ollama pull llama3.2-vision:11b
```

The FastAPI backend reads `OLLAMA_MODEL` at startup via `os.getenv()`. All other code remains identical.

---

> **First step:** Set `export OLLAMA_MODELS=$(pwd)/models`, run `ollama pull llava:7b`, then test it manually from the CLI with a screenshot (`ollama run llava:7b "What do you see?" test.png`). Once the model describes your screenshot correctly, every other layer is just plumbing around it.