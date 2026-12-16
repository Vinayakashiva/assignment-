"""Gemini Live API ephemeral token provisioning and transliteration endpoints."""

import datetime
import logging

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel

from app.config import get_settings
from app.services.stt import transliterate_devanagari_to_roman

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["gemini-live"])


class TransliterateRequest(BaseModel):
    """Request payload for Devanagari-to-Roman transliteration."""

    text: str


class TransliterateResponse(BaseModel):
    """Transliterated output preserving English words."""

    text: str


def _normalize_model_resource(model_name: str) -> str:
    clean = model_name.strip()
    if not clean:
        return "models/gemini-transcribe-live-1"
    return clean if clean.startswith("models/") else f"models/{clean}"


def create_gemini_ephemeral_token() -> dict:
    """Mint a short-lived single-use Gemini Live API ephemeral token server-side."""
    settings = get_settings()
    api_key = settings.GEMINI_API_KEY.strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured. Add GEMINI_API_KEY in environment variables."
        )

    from google import genai
    from google.genai import types

    api_version = settings.GEMINI_API_VERSION.strip() or "v1alpha"
    model_resource = _normalize_model_resource(settings.GEMINI_LIVE_MODEL)
    now = datetime.datetime.now(tz=datetime.timezone.utc)

    client = genai.Client(
        api_key=api_key,
        http_options={"api_version": api_version},
    )
    token = client.auth_tokens.create(
        config=types.CreateAuthTokenConfig(
            uses=1,
            expire_time=now + datetime.timedelta(minutes=30),
            new_session_expire_time=now + datetime.timedelta(minutes=2),
        )
    )

    ws_url = (
        f"wss://generativelanguage.googleapis.com/ws/"
        f"google.ai.generativelanguage.{api_version}.GenerativeService."
        f"BidiGenerateContentConstrained?access_token={token.name}"
    )

    return {
        "token": token.name,
        "ws_url": ws_url,
        "model": model_resource,
        "api_version": api_version,
        "expires_at": (now + datetime.timedelta(minutes=30)).isoformat(),
    }


@router.post(
    "/gemini/token",
    summary="Mint a short-lived ephemeral token for direct browser-to-Gemini Live WebSocket",
)
def get_gemini_live_token() -> dict:
    """Provision an ephemeral access token without exposing GEMINI_API_KEY to the browser."""
    try:
        return create_gemini_ephemeral_token()
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("Failed to create Gemini Live ephemeral token")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Gemini Live token error: {exc}",
        ) from exc


@router.post(
    "/transliterate",
    response_model=TransliterateResponse,
    summary="Romanize Devanagari Hindi words to Latin script while preserving English",
)
def transliterate_text(payload: TransliterateRequest) -> TransliterateResponse:
    """Convert Devanagari script spans to Latin (ITRANS) for Hinglish romanized mode."""
    return TransliterateResponse(text=transliterate_devanagari_to_roman(payload.text))
