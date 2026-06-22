---
name: file-structure
model: composer-2.5[fast=true]
description: file structure of the project
---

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
│   ├── crop.py          ← Full-screen screenshot crop dialog.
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