"""HTTP chunk transcription endpoint for serverless (Vercel) + Groq Whisper streaming."""

import logging
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from app.db import get_db
from app.models import Transcription, default_transcription_title
from app.services.stt import get_stt_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["stt"])


@router.post(
    "/transcribe-chunk",
    summary="Transcribe an uploaded WAV speech chunk (partial or final) and auto-save finals",
)
def transcribe_chunk(
    file: UploadFile = File(...),
    language: str = Form("auto"),
    romanize: bool = Form(False),
    is_final: bool = Form(True),
    save_session: bool = Form(True),
    session_id: Optional[int] = Form(None),
    title: Optional[str] = Form(None),
    db: Session = Depends(get_db),
) -> dict:
    """Transcribe a short WAV audio chunk and persist finalized speech to the database."""
    audio_bytes = file.file.read()
    if not audio_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded audio chunk is empty",
        )

    stt = get_stt_service()
    try:
        result = stt.transcribe_wav_bytes(
            wav_bytes=audio_bytes,
            filename=file.filename or "audio.wav",
            language=language,
            romanize=romanize,
            beam_size=1 if not is_final else None,
        )
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("Chunk transcription failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Transcription failed: {exc}",
        ) from exc

    if not is_final:
        return {
            "type": "partial",
            "text": result.text,
            "language": result.language,
            "confidence": result.confidence,
            "duration_seconds": result.duration_seconds,
        }

    saved_id: Optional[int] = session_id
    if result.text:
        if save_session and session_id is not None:
            record = db.get(Transcription, session_id)
            if record is not None:
                record.text = f"{record.text} {result.text}".strip()
                record.duration_seconds = round(
                    (record.duration_seconds or 0.0) + result.duration_seconds, 3
                )
                if result.language and result.language != "unknown":
                    record.detected_language = result.language
                if result.confidence is not None:
                    if record.confidence is not None:
                        record.confidence = round((record.confidence + result.confidence) / 2.0, 3)
                    else:
                        record.confidence = result.confidence
                db.add(record)
                db.commit()
                db.refresh(record)
                saved_id = record.id
            else:
                saved_id = None

        if saved_id is None or not save_session:
            record = Transcription(
                title=(title.strip() if title and title.strip() else None)
                or default_transcription_title(),
                text=result.text,
                detected_language=result.language,
                confidence=result.confidence,
                duration_seconds=result.duration_seconds,
            )
            db.add(record)
            db.commit()
            db.refresh(record)
            saved_id = record.id

    return {
        "type": "final",
        "text": result.text,
        "language": result.language,
        "confidence": result.confidence,
        "id": saved_id,
        "duration_seconds": result.duration_seconds,
    }
