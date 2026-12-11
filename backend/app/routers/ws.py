"""WebSocket streaming endpoint for real-time multilingual Speech-to-Text."""

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.config import get_settings
from app.db import SessionLocal
from app.models import Transcription, default_transcription_title
from app.services.stt import STTService, TranscriptionResult, get_stt_service

logger = logging.getLogger(__name__)
router = APIRouter(tags=["websocket"])


@dataclass
class StreamingSessionState:
    """Per-connection rolling audio buffer and session persistence state."""

    language: str = "auto"
    romanize: bool = False
    save_session: bool = True
    session_title: Optional[str] = None
    active: bool = False
    session_record_id: Optional[int] = None
    segment_count: int = 0
    confidence_sum: float = 0.0
    confidence_count: int = 0

    audio_buffer: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))
    samples_since_partial: int = 0
    last_partial_text: str = ""
    closed: bool = False


def _persist_final_segment(
    state: StreamingSessionState,
    result: TranscriptionResult,
) -> int:
    """Save a finalized segment to PostgreSQL, grouping into one session record when enabled."""
    db = SessionLocal()
    try:
        if state.save_session and state.session_record_id is not None:
            record = db.get(Transcription, state.session_record_id)
            if record is not None:
                record.text = f"{record.text} {result.text}".strip()
                record.duration_seconds = round(
                    (record.duration_seconds or 0.0) + result.duration_seconds, 3
                )
                if result.language and result.language != "unknown":
                    record.detected_language = result.language
                if result.confidence is not None:
                    state.confidence_sum += result.confidence
                    state.confidence_count += 1
                    record.confidence = round(
                        state.confidence_sum / state.confidence_count, 3
                    )
                db.add(record)
                db.commit()
                db.refresh(record)
                return record.id

        if result.confidence is not None:
            state.confidence_sum += result.confidence
            state.confidence_count += 1

        record = Transcription(
            title=state.session_title or default_transcription_title(),
            text=result.text,
            detected_language=result.language,
            confidence=result.confidence,
            duration_seconds=result.duration_seconds,
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        if state.save_session:
            state.session_record_id = record.id
        return record.id
    finally:
        db.close()


async def _send_json_safe(websocket: WebSocket, payload: dict) -> bool:
    """Send JSON over WebSocket without raising if the socket already closed."""
    try:
        await websocket.send_text(json.dumps(payload, ensure_ascii=False))
        return True
    except Exception:
        return False


async def _finalize_buffer(
    websocket: WebSocket,
    state: StreamingSessionState,
    stt: STTService,
    audio_slice: np.ndarray,
    force_vad_ms: Optional[int] = None,
) -> None:
    """Run final transcription on an audio slice, persist to DB, and emit 'final'."""
    settings = get_settings()
    if len(audio_slice) < int(0.25 * settings.SAMPLE_RATE):
        return

    speech_segments = await asyncio.to_thread(
        stt.detect_speech_segments,
        audio_slice,
        force_vad_ms if force_vad_ms is not None else settings.VAD_SILENCE_MS,
    )
    if not speech_segments:
        return

    speech_span_ms = (
        (speech_segments[-1]["end"] - speech_segments[0]["start"])
        / float(settings.SAMPLE_RATE)
    ) * 1000.0
    if speech_span_ms < settings.MIN_SPEECH_MS and force_vad_ms is None:
        return

    await _send_json_safe(websocket, {"type": "status", "status": "processing"})
    result = await asyncio.to_thread(
        stt.transcribe_audio,
        audio_slice,
        language=state.language,
        beam_size=settings.WHISPER_BEAM_SIZE,
        romanize=state.romanize,
    )
    if not result.text:
        return

    db_id = await asyncio.to_thread(_persist_final_segment, state, result)
    state.segment_count += 1
    await _send_json_safe(
        websocket,
        {
            "type": "final",
            "text": result.text,
            "language": result.language,
            "confidence": result.confidence,
            "id": db_id,
            "duration_seconds": result.duration_seconds,
        },
    )


@router.websocket("/ws/transcribe")
async def websocket_transcribe(websocket: WebSocket) -> None:
    """Stream 16kHz mono PCM16 audio chunks and return partial/final transcriptions."""
    await websocket.accept()
    settings = get_settings()
    stt = get_stt_service()
    state = StreamingSessionState()
    audio_event = asyncio.Event()
    buffer_lock = asyncio.Lock()

    async def process_loop() -> None:
        partial_sample_threshold = int(
            settings.PARTIAL_INTERVAL_MS * settings.SAMPLE_RATE / 1000
        )
        dynamic_partial_samples = partial_sample_threshold
        max_buffer_samples = int(settings.MAX_BUFFER_SECONDS * settings.SAMPLE_RATE)
        min_eval_samples = int(0.45 * settings.SAMPLE_RATE)
        preroll_samples = int(0.5 * settings.SAMPLE_RATE)

        while not state.closed:
            await audio_event.wait()
            audio_event.clear()

            if state.closed:
                break

            async with buffer_lock:
                buf_len = len(state.audio_buffer)
                if buf_len < min_eval_samples:
                    continue
                buf_snapshot = state.audio_buffer.copy()
                since_partial = state.samples_since_partial

            try:
                speech_segments = await asyncio.to_thread(
                    stt.detect_speech_segments,
                    buf_snapshot,
                    settings.VAD_SILENCE_MS,
                )

                if not speech_segments:
                    # Keep short pre-roll only so silence never grows unbounded.
                    async with buffer_lock:
                        if len(state.audio_buffer) > preroll_samples:
                            state.audio_buffer = state.audio_buffer[-preroll_samples:]
                        state.samples_since_partial = 0
                    continue

                last_speech_end = speech_segments[-1]["end"]
                trailing_silence_ms = (
                    (buf_len - last_speech_end) / float(settings.SAMPLE_RATE)
                ) * 1000.0
                speech_span_ms = (
                    (last_speech_end - speech_segments[0]["start"])
                    / float(settings.SAMPLE_RATE)
                ) * 1000.0

                pause_detected = trailing_silence_ms >= settings.VAD_SILENCE_MS
                buffer_full = buf_len >= max_buffer_samples

                if pause_detected or buffer_full:
                    async with buffer_lock:
                        state.audio_buffer = state.audio_buffer[buf_len:]
                        state.samples_since_partial = 0
                        state.last_partial_text = ""

                    if speech_span_ms >= settings.MIN_SPEECH_MS:
                        await _finalize_buffer(websocket, state, stt, buf_snapshot)
                elif (
                    since_partial >= dynamic_partial_samples
                    and speech_span_ms >= settings.MIN_SPEECH_MS
                ):
                    await _send_json_safe(
                        websocket, {"type": "status", "status": "processing"}
                    )
                    started_at = time.monotonic()
                    result = await asyncio.to_thread(
                        stt.transcribe_audio,
                        buf_snapshot,
                        language=state.language,
                        beam_size=1,
                        romanize=state.romanize,
                    )
                    elapsed_s = time.monotonic() - started_at
                    # Adapt partial interval on slower CPUs so pauses finalize promptly.
                    dynamic_partial_samples = max(
                        partial_sample_threshold,
                        int(min(6.0, elapsed_s * 1.5) * settings.SAMPLE_RATE),
                    )
                    async with buffer_lock:
                        state.samples_since_partial = 0

                    if result.text and result.text != state.last_partial_text:
                        state.last_partial_text = result.text
                        await _send_json_safe(
                            websocket,
                            {"type": "partial", "text": result.text},
                        )
            except Exception as exc:
                logger.exception("Error during streaming transcription")
                await _send_json_safe(
                    websocket,
                    {"type": "error", "message": f"Transcription error: {exc}"},
                )

    worker_task = asyncio.create_task(process_loop())
    await _send_json_safe(websocket, {"type": "status", "status": "ready"})

    try:
        while True:
            message = await websocket.receive()
            msg_type = message.get("type")

            if msg_type == "websocket.disconnect":
                break

            if message.get("bytes") is not None:
                raw_bytes: bytes = message["bytes"]
                if not raw_bytes:
                    continue
                if len(raw_bytes) % 2 != 0:
                    raw_bytes = raw_bytes[:-1]
                if not raw_bytes:
                    continue

                pcm16 = np.frombuffer(raw_bytes, dtype=np.int16)
                samples = pcm16.astype(np.float32) / 32768.0

                async with buffer_lock:
                    if not state.active:
                        state.active = True
                    state.audio_buffer = np.concatenate([state.audio_buffer, samples])
                    state.samples_since_partial += len(samples)
                audio_event.set()

            elif message.get("text") is not None:
                try:
                    control = json.loads(message["text"])
                except json.JSONDecodeError:
                    await _send_json_safe(
                        websocket,
                        {"type": "error", "message": "Invalid JSON control message"},
                    )
                    continue

                ctrl_type = control.get("type")
                if ctrl_type == "start":
                    async with buffer_lock:
                        state.language = str(control.get("language") or "auto")
                        state.romanize = bool(control.get("romanize", False))
                        state.save_session = bool(control.get("save_session", True))
                        title = control.get("title")
                        state.session_title = str(title).strip() if title else None
                        state.active = True
                        state.session_record_id = None
                        state.segment_count = 0
                        state.confidence_sum = 0.0
                        state.confidence_count = 0
                        state.audio_buffer = np.empty(0, dtype=np.float32)
                        state.samples_since_partial = 0
                        state.last_partial_text = ""

                    await _send_json_safe(
                        websocket,
                        {"type": "status", "status": "started", "language": state.language},
                    )

                elif ctrl_type == "config":
                    if "language" in control:
                        state.language = str(control["language"] or "auto")
                    if "romanize" in control:
                        state.romanize = bool(control["romanize"])

                elif ctrl_type == "stop":
                    async with buffer_lock:
                        remaining = state.audio_buffer.copy()
                        state.audio_buffer = np.empty(0, dtype=np.float32)
                        state.samples_since_partial = 0
                        state.last_partial_text = ""
                        state.active = False

                    try:
                        await _finalize_buffer(
                            websocket,
                            state,
                            stt,
                            remaining,
                            force_vad_ms=200,
                        )
                    except Exception as exc:
                        logger.exception("Error flushing audio on stop")
                        await _send_json_safe(
                            websocket,
                            {"type": "error", "message": f"Flush error: {exc}"},
                        )

                    saved_id = state.session_record_id
                    state.session_record_id = None
                    await _send_json_safe(
                        websocket,
                        {
                            "type": "status",
                            "status": "stopped",
                            "session_id": saved_id,
                        },
                    )
                else:
                    await _send_json_safe(
                        websocket,
                        {"type": "error", "message": f"Unknown control type: {ctrl_type}"},
                    )

    except WebSocketDisconnect:
        logger.debug("WebSocket client disconnected")
    except Exception as exc:
        logger.exception("WebSocket handler error")
        await _send_json_safe(websocket, {"type": "error", "message": str(exc)})
    finally:
        state.closed = True
        audio_event.set()
        worker_task.cancel()
        try:
            await worker_task
        except asyncio.CancelledError:
            pass
