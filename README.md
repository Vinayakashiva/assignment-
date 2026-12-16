# Speech to Text — Real-time Multilingual & Hinglish Transcriber

A full-stack web application that streams microphone audio in real time, transcribes multilingual and code-switched speech (such as **Hindi + English / Hinglish**) using self-hosted **faster-whisper**, persists transcriptions in **PostgreSQL**, and provides a **React** dashboard with full CRUD, search, filtering, and export.

---

## Architecture

```
+-----------------------------------------------------------------------+
| Browser (React + Vite)                                                |
|  - Live Transcribe: AudioWorklet (downsample -> 16kHz mono PCM16)     |
|  - Dashboard: Search, Language Filter, Pagination, CRUD, TXT/JSON     |
+-----------------------------------+-----------------------------------+
                                    |
                     HTTP (/api/*) & WebSocket (/ws/transcribe)
                                    |
+-----------------------------------v-----------------------------------+
| Reverse Proxy (Vite dev server / Nginx in Docker)                     |
+-----------------------------------+-----------------------------------+
                                    |
+-----------------------------------v-----------------------------------+
| FastAPI + Uvicorn (Python 3.11)                                       |
|  - REST CRUD Router (/api/transcriptions, /docs)                      |
|  - WebSocket Streaming (/ws/transcribe)                               |
|     * Rolling PCM16 -> float32 buffer per connection                  |
|     * Silero VAD (faster_whisper.vad) detects speech & ~700ms pauses  |
|     * Thread-pool inference via asyncio.to_thread(STTService)         |
|     * Auto-save & session grouping on every finalized segment         |
+-----------------------------------+-----------------------------------+
                                    |
+-----------------------------------v-----------------------------------+
| PostgreSQL 16 (SQLAlchemy 2.0 + Alembic)                              |
|  - Table: transcriptions (created_at B-tree index + pg_trgm GIN index)|
+-----------------------------------------------------------------------+
```

---

## Project Structure

```text
.
├── backend/
│   ├── alembic/
│   │   ├── versions/0001_create_transcriptions_table.py
│   │   ├── env.py
│   │   └── script.py.mako
│   ├── app/
│   │   ├── routers/
│   │   │   ├── transcriptions.py   # REST CRUD + TXT/JSON export
│   │   │   └── ws.py               # WebSocket streaming + VAD buffer + DB save
│   │   ├── services/
│   │   │   └── stt.py              # faster-whisper singleton, Silero VAD, transliteration
│   │   ├── config.py               # Pydantic Settings (.env)
│   │   ├── db.py                   # SQLAlchemy 2.0 engine & SessionLocal
│   │   ├── main.py                 # FastAPI app, CORS, lifespan model preload
│   │   ├── models.py               # Transcription ORM model
│   │   └── schemas.py              # Pydantic v2 schemas
│   ├── tests/
│   │   └── test_transcriptions.py  # Pytest CRUD + WebSocket + transliteration tests
│   ├── alembic.ini
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── audio/worklet.js        # AudioWorkletProcessor (16kHz mono PCM16, ~250ms)
│   │   ├── pages/
│   │   │   ├── Live.jsx            # Live microphone streaming UI
│   │   │   └── Dashboard.jsx       # History table, search, filter, CRUD modals
│   │   ├── api.js                  # REST & WS URL helpers
│   │   ├── App.jsx
│   │   ├── index.css
│   │   └── main.jsx
│   ├── Dockerfile
│   ├── index.html
│   ├── nginx.conf
│   ├── package.json
│   └── vite.config.js
├── .env.example
├── docker-compose.yml
└── README.md
```

---

## Quick Start (Docker Compose)

Run the entire stack (PostgreSQL + FastAPI backend + React/Nginx frontend) with one command:

**Windows CMD:**
```cmd
copy .env.example .env
docker compose up --build
```

**Linux / macOS:**
```bash
cp .env.example .env
docker compose up --build
```

- **Frontend UI:** `http://localhost:3000`
- **Backend API & OpenAPI Docs:** `http://localhost:8000/docs`
- **Health Check:** `http://localhost:8000/health`

> On first startup, `faster-whisper` downloads the configured Whisper model (default `small`) into the `whisper_cache` Docker volume so subsequent restarts are fast.

To use a GPU with `large-v3`, set `WHISPER_MODEL_SIZE=large-v3`, `WHISPER_DEVICE=cuda`, and `WHISPER_COMPUTE_TYPE=float16` in `.env` and attach an NVIDIA runtime to the `backend` service.

---

## Single-Project Cloud Deployment (Vercel + Neon Postgres + Gemini Live API)

You can deploy both the React frontend and FastAPI backend together in **one Vercel project** with **no GPU required** using [vercel.json](vercel.json), [api/index.py](api/index.py), and Google's **Gemini Live API**:

1. Create a free PostgreSQL database on [Neon](https://neon.tech) and copy its `DATABASE_URL` (`postgresql://...?sslmode=require`).
2. Create a free Gemini API key in [Google AI Studio](https://aistudio.google.com/apikey) (`GEMINI_API_KEY`).
3. Import the repository root (`.`) on Vercel (leave **Root Directory** as `./`, since `vercel.json` builds `frontend/` and routes `/api/*`, `/health`, and `/docs` to `api/index.py`).
4. Add environment variables in Vercel:
   - `DATABASE_URL` = your Neon Postgres connection string
   - `GEMINI_API_KEY` = your Google AI Studio API key
   - `GEMINI_LIVE_MODEL` = `gemini-4-live` *(optional; e.g., `gemini-2.5-flash-native-audio-preview-12-2025` or `gemini-transcribe-live-1`)*
5. Deploy — the backend mints short-lived ephemeral tokens at `POST /api/gemini/token` (keeping `GEMINI_API_KEY` secret), and the browser streams 16 kHz PCM16 audio directly over WebSockets to Google's Gemini Live API (`BidiGenerateContentConstrained`) while saving finalized turns to Neon Postgres.

*(Optional fallback: setting `GROQ_API_KEY` instead of `GEMINI_API_KEY` switches to Groq Whisper HTTP chunk transcription.)*

---

## Local Development Setup

### Quick One-Command Local Run (Windows)

Run migrations + backend + frontend together in one terminal (PowerShell or CMD):

```cmd
.\start.bat
```

Open `http://localhost:5173` (backend API docs at `http://localhost:8000/docs`). Press `Ctrl+C` to stop both servers.

### 1. Backend (Python 3.11)

**Windows CMD:**
```cmd
cd backend
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
cd backend
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Configure `DATABASE_URL` in `.env` (PostgreSQL or SQLite for quick local runs), run migrations, and start Uvicorn:

```bash
alembic upgrade head
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Run backend tests:

```bash
pytest -v
```

### 2. Frontend (React + Vite)

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Vite proxies `/api`, `/health`, and `/ws` to `http://localhost:8000`.

---

## Multilingual & Hinglish Handling

1. **Auto-Detection by Default (`language=None`)**: When the UI selector is set to `Auto`, `faster-whisper` detects the spoken language dynamically instead of forcing a single language. Users can also explicitly lock `Hindi (hi)` or `English (en)` from the dropdown.
2. **Code-Switching Prompt Bias (`initial_prompt`)**: `WHISPER_INITIAL_PROMPT` defaults to a mixed Hindi/English sample (`"Haan, main kal meeting mein aaunga, but pehle project update bhejna hai..."`) so Whisper expects mid-sentence Hinglish switches rather than forcing everything into one script.
3. **Optional Romanization Toggle**: By default, text is emitted exactly as Whisper outputs it (Devanagari for Hindi words, Latin for English words). Toggling **"Romanize Devanagari Hindi to Latin script"** runs `indic-transliteration` (Devanagari -> ITRANS) only on Devanagari spans, preserving English words untouched.
4. **VAD-Driven Streaming & Session Grouping**:
   - The browser's `AudioWorklet` downsamples microphone input to 16 kHz mono PCM16 and sends ~250ms chunks over `/ws/transcribe`.
   - The backend runs Silero VAD (`faster_whisper.vad.get_speech_timestamps` + `vad_filter=True`) on the rolling buffer.
   - Every ~1.2s of ongoing speech (`PARTIAL_INTERVAL_MS`), a fast `beam_size=1` partial transcript is sent.
   - After ~700ms of silence (`VAD_SILENCE_MS`), a `beam_size=3` final transcript is emitted, persisted to PostgreSQL immediately, and concatenated into the active recording session record (or saved as individual rows if session grouping is unchecked).

---

## WebSocket Protocol (`/ws/transcribe`)

- **Client -> Server**:
  - Text control frames:
    - `{"type": "start", "language": "auto", "romanize": false, "save_session": true, "title": "..."}`
    - `{"type": "config", "language": "hi", "romanize": true}`
    - `{"type": "stop"}`
  - Binary audio frames: raw 16 kHz mono signed 16-bit PCM (`Int16`) chunks (~250ms / 8000 bytes).
- **Server -> Client**:
  - `{"type": "partial", "text": "..."}`
  - `{"type": "final", "text": "...", "language": "hi", "confidence": 0.91, "id": 12, "duration_seconds": 3.2}`
  - `{"type": "error", "message": "..."}`
  - `{"type": "status", "status": "ready" | "started" | "stopped", "session_id": 12}`

---

## Known Limitations

- **CPU vs. GPU Latency**: Running `small` (int8) on CPU typically takes 0.5–1.8s per inference pass, which can delay partial updates on slower CPUs. GPU (`cuda` + `float16`) reduces latency to <200ms and makes `large-v3` practical for real time.
- **Code-Switching Accuracy**: Whisper models sometimes transcribe short Hindi fillers into English phonetics or switch between Devanagari and Urdu/Arabic scripts depending on accent and background noise. Larger models (`medium` / `large-v3`) improve Hinglish consistency significantly.
- **Re-transcribing Rolling Buffer**: Partial results re-decode the active utterance buffer until a 700ms pause occurs; very long monologues without pauses hit `MAX_BUFFER_SECONDS` (default 30s) and force a segment split.
- **Browser Mic Context**: `navigator.mediaDevices.getUserMedia` and `AudioWorklet` require `localhost` or HTTPS in modern browsers.

---

## Future Improvements

- **Word-level timestamps & speaker diarization** (e.g., integrating `pyannote.audio` or Whisper word timestamps).
- **Audio file upload** endpoint & UI for batch transcribing `.wav`/`.mp3`/`.m4a` recordings.
- **Smarter Hinglish romanization** using a conversational transliteration model instead of strict ITRANS orthography.
- **Authentication & multi-user workspaces** with role-based access control.
- **Opus / WebM compressed streaming** over WebSocket to reduce mobile bandwidth usage.
