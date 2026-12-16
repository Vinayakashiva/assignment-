"""Pytest suite for transcriptions CRUD, search, pagination, and export endpoints."""

import os
from typing import Generator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

# Disable Whisper model download/load during CRUD unit tests.
os.environ["LOAD_MODEL_ON_STARTUP"] = "false"
os.environ["DATABASE_URL"] = "sqlite:///:memory:"

from app.config import Settings  # noqa: E402
from app.db import Base, get_db  # noqa: E402
from app.main import app  # noqa: E402
from app.routers import gemini_live as gemini_live_router  # noqa: E402
from app.routers import stt_http as stt_http_router  # noqa: E402
from app.routers import ws as ws_router  # noqa: E402
from app.services.stt import STTService, TranscriptionResult, transliterate_devanagari_to_roman  # noqa: E402


@pytest.fixture()
def client() -> Generator[TestClient, None, None]:
    """Provide a FastAPI TestClient backed by a fresh in-memory SQLite DB."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    def override_get_db() -> Generator[Session, None, None]:
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"


def test_create_and_get_transcription(client: TestClient) -> None:
    payload = {
        "title": "Standup Notes",
        "text": "Haan, aaj release finalize karna hai.",
        "detected_language": "hi",
        "confidence": 0.92,
        "duration_seconds": 12.5,
    }
    create_res = client.post("/api/transcriptions", json=payload)
    assert create_res.status_code == 201
    created = create_res.json()
    assert created["id"] >= 1
    assert created["title"] == "Standup Notes"
    assert created["text"] == payload["text"]
    assert created["detected_language"] == "hi"
    assert created["confidence"] == pytest.approx(0.92)
    assert created["duration_seconds"] == pytest.approx(12.5)

    get_res = client.get(f"/api/transcriptions/{created['id']}")
    assert get_res.status_code == 200
    assert get_res.json()["id"] == created["id"]


def test_create_defaults_title_and_rejects_blank_text(client: TestClient) -> None:
    res_ok = client.post("/api/transcriptions", json={"text": "Hello world"})
    assert res_ok.status_code == 201
    assert res_ok.json()["title"].startswith("Untitled - ")

    res_bad = client.post("/api/transcriptions", json={"text": "   "})
    assert res_bad.status_code == 422


def test_list_search_filter_sort_and_pagination(client: TestClient) -> None:
    samples = [
        {"title": "Alpha", "text": "Meeting kal 10 baje hai", "detected_language": "hi", "duration_seconds": 5.0},
        {"title": "Beta", "text": "Quarterly roadmap review", "detected_language": "en", "duration_seconds": 8.0},
        {"title": "Gamma", "text": "Project update aur meeting notes", "detected_language": "hi", "duration_seconds": 11.0},
    ]
    for sample in samples:
        res = client.post("/api/transcriptions", json=sample)
        assert res.status_code == 201

    # Pagination
    page1 = client.get("/api/transcriptions?page=1&page_size=2&sort=asc")
    assert page1.status_code == 200
    body1 = page1.json()
    assert body1["total"] == 3
    assert body1["total_pages"] == 2
    assert len(body1["items"]) == 2
    assert body1["items"][0]["title"] == "Alpha"

    # Search by query
    search_res = client.get("/api/transcriptions?q=meeting")
    assert search_res.status_code == 200
    assert search_res.json()["total"] == 2

    # Filter by language
    lang_res = client.get("/api/transcriptions?language=en")
    assert lang_res.status_code == 200
    assert lang_res.json()["total"] == 1
    assert lang_res.json()["items"][0]["title"] == "Beta"


def test_update_delete_and_export_transcription(client: TestClient) -> None:
    create_res = client.post(
        "/api/transcriptions",
        json={"title": "Draft", "text": "Initial text", "detected_language": "en"},
    )
    item_id = create_res.json()["id"]

    # Update
    put_res = client.put(
        f"/api/transcriptions/{item_id}",
        json={"title": "Updated Title", "text": "Updated transcript text"},
    )
    assert put_res.status_code == 200
    assert put_res.json()["title"] == "Updated Title"
    assert put_res.json()["text"] == "Updated transcript text"

    # Export TXT
    txt_res = client.get(f"/api/transcriptions/{item_id}/export?format=txt")
    assert txt_res.status_code == 200
    assert "text/plain" in txt_res.headers["content-type"]
    assert "Updated transcript text" in txt_res.text

    # Export JSON
    json_res = client.get(f"/api/transcriptions/{item_id}/export?format=json")
    assert json_res.status_code == 200
    assert json_res.json()["title"] == "Updated Title"

    # Delete
    del_res = client.delete(f"/api/transcriptions/{item_id}")
    assert del_res.status_code == 204

    # Verify 404 after delete
    missing_res = client.get(f"/api/transcriptions/{item_id}")
    assert missing_res.status_code == 404


def test_transliterate_hinglish_preserves_english() -> None:
    mixed = "हाँ, मैं कल meeting में आऊंगा"
    roman = transliterate_devanagari_to_roman(mixed)
    assert "meeting" in roman
    assert not any("\u0900" <= ch <= "\u097f" for ch in roman)


def test_websocket_streaming_session_persistence(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify WebSocket start -> binary chunks -> final -> stop persists a session record."""
    import numpy as np

    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)
    monkeypatch.setattr(ws_router, "SessionLocal", TestingSessionLocal)

    class FakeSTTService:
        is_loaded = True

        def detect_speech_segments(self, audio, min_silence_duration_ms=700):
            return [{"start": 0, "end": len(audio)}] if len(audio) > 0 else []

        def transcribe_audio(self, audio, language=None, beam_size=None, romanize=False):
            return TranscriptionResult(
                text="Haan kal meeting hai",
                language="hi",
                confidence=0.91,
                duration_seconds=round(len(audio) / 16000.0, 3),
            )

    monkeypatch.setattr(ws_router, "get_stt_service", lambda: FakeSTTService())

    def override_get_db() -> Generator[Session, None, None]:
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    with client.websocket_connect("/ws/transcribe") as websocket:
        ready = websocket.receive_json()
        assert ready["status"] == "ready"

        websocket.send_json({"type": "start", "language": "auto", "save_session": True})
        started = websocket.receive_json()
        assert started["status"] == "started"

        # Send ~0.5s of 16kHz PCM16 audio
        chunk = (np.ones(8000, dtype=np.int16) * 500).tobytes()
        websocket.send_bytes(chunk)
        websocket.send_json({"type": "stop"})

        messages = []
        while True:
            msg = websocket.receive_json()
            messages.append(msg)
            if msg.get("type") == "status" and msg.get("status") == "stopped":
                break

        finals = [m for m in messages if m.get("type") == "final"]
        assert len(finals) == 1
        assert finals[0]["text"] == "Haan kal meeting hai"
        assert finals[0]["language"] == "hi"
        assert finals[0]["confidence"] == 0.91
        saved_id = finals[0]["id"]
        assert saved_id >= 1

    # Confirm persisted in REST API
    fetched = client.get(f"/api/transcriptions/{saved_id}")
    assert fetched.status_code == 200
    assert fetched.json()["text"] == "Haan kal meeting hai"

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)


def test_stt_auto_device_falls_back_to_cpu_without_cublas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    svc = STTService(Settings(WHISPER_DEVICE="auto", WHISPER_COMPUTE_TYPE="auto"))
    monkeypatch.setattr(svc, "_cuda_runtime_available", lambda: False)
    assert svc._resolve_device_and_compute() == ("cpu", "int8")


def test_vercel_cors_origin_allowed(client: TestClient) -> None:
    res = client.options(
        "/api/transcriptions",
        headers={
            "Origin": "https://assignment-zh25.vercel.app",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert res.status_code == 200
    assert res.headers.get("access-control-allow-origin") == "https://assignment-zh25.vercel.app"


def test_http_transcribe_chunk_partial_and_final_session_save(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify POST /api/transcribe-chunk handles partial and session-grouped final saves."""

    class FakeHttpSTT:
        def transcribe_wav_bytes(
            self,
            wav_bytes: bytes,
            filename: str = "audio.wav",
            language: str = "auto",
            romanize: bool = False,
            beam_size=None,
        ) -> TranscriptionResult:
            return TranscriptionResult(
                text="Haan kal meeting hai",
                language="hi",
                confidence=0.93,
                duration_seconds=1.5,
            )

    monkeypatch.setattr(stt_http_router, "get_stt_service", lambda: FakeHttpSTT())

    # 1. Partial chunk should NOT persist to DB
    partial_res = client.post(
        "/api/transcribe-chunk",
        files={"file": ("chunk.wav", b"RIFFfakewavbytes", "audio/wav")},
        data={"language": "auto", "is_final": "false", "save_session": "true"},
    )
    assert partial_res.status_code == 200
    assert partial_res.json()["type"] == "partial"
    assert partial_res.json()["text"] == "Haan kal meeting hai"
    assert client.get("/api/transcriptions").json()["total"] == 0

    # 2. First final chunk creates a new session record
    final1 = client.post(
        "/api/transcribe-chunk",
        files={"file": ("chunk.wav", b"RIFFfakewavbytes", "audio/wav")},
        data={"language": "auto", "is_final": "true", "save_session": "true", "title": "Standup"},
    )
    assert final1.status_code == 200
    body1 = final1.json()
    assert body1["type"] == "final"
    session_id = body1["id"]
    assert session_id >= 1

    # 3. Second final chunk with session_id appends to the same record
    final2 = client.post(
        "/api/transcribe-chunk",
        files={"file": ("chunk.wav", b"RIFFfakewavbytes", "audio/wav")},
        data={
            "language": "auto",
            "is_final": "true",
            "save_session": "true",
            "session_id": str(session_id),
        },
    )
    assert final2.status_code == 200
    assert final2.json()["id"] == session_id

    saved = client.get(f"/api/transcriptions/{session_id}").json()
    assert saved["title"] == "Standup"
    assert saved["text"] == "Haan kal meeting hai Haan kal meeting hai"
    assert saved["duration_seconds"] == pytest.approx(3.0)


def test_gemini_token_and_transliterate_endpoints(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify POST /api/gemini/token and POST /api/transliterate endpoints."""
    monkeypatch.setattr(
        gemini_live_router,
        "create_gemini_ephemeral_token",
        lambda: {
            "token": "auth_tokens/mock-ephemeral-token",
            "ws_url": "wss://generativelanguage.googleapis.com/ws/mock?access_token=auth_tokens/mock-ephemeral-token",
            "model": "models/gemini-4-live",
            "api_version": "v1alpha",
            "expires_at": "2026-12-16T18:00:00+00:00",
        },
    )

    token_res = client.post("/api/gemini/token")
    assert token_res.status_code == 200
    token_body = token_res.json()
    assert token_body["token"] == "auth_tokens/mock-ephemeral-token"
    assert token_body["model"] == "models/gemini-4-live"
    assert "access_token=" in token_body["ws_url"]

    trans_res = client.post(
        "/api/transliterate",
        json={"text": "हाँ, कल meeting में मिलते हैं"},
    )
    assert trans_res.status_code == 200
    romanized = trans_res.json()["text"]
    assert "meeting" in romanized
    assert not any("\u0900" <= ch <= "\u097f" for ch in romanized)


def test_postgres_url_fallback_normalization(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("POSTGRES_URL", "postgres://user:pass@ep-test.neon.tech/neondb?sslmode=require")
    s = Settings(_env_file=None)
    assert s.DATABASE_URL == "postgresql+psycopg2://user:pass@ep-test.neon.tech/neondb?sslmode=require"
