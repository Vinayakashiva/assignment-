"""FastAPI application entrypoint with lifecycle management and routers."""

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.db import Base, engine
from app.routers.gemini_live import router as gemini_live_router
from app.routers.stt_http import router as stt_http_router
from app.routers.transcriptions import router as transcriptions_router
from app.services.stt import get_stt_service

settings = get_settings()

logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# WebSocket + faster-whisper streaming is enabled outside Vercel serverless deployments.
ws_router = None
if not settings.is_vercel:
    try:
        from app.routers.ws import router as _ws_router

        ws_router = _ws_router
    except ImportError as exc:
        logger.warning("WebSocket local STT router disabled (missing optional ML deps): %s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize DB tables and preload the local Whisper model when running local STT."""
    Base.metadata.create_all(bind=engine)

    if (
        settings.LOAD_MODEL_ON_STARTUP
        and settings.effective_stt_provider == "local"
        and ws_router is not None
    ):
        stt = get_stt_service()
        logger.info("Preloading Whisper model '%s' at startup...", settings.WHISPER_MODEL_SIZE)
        await asyncio.to_thread(stt.load_model)

    yield


app = FastAPI(
    title=settings.APP_NAME,
    version="1.0.0",
    description=(
        "Real-time multilingual (Hinglish/Hindi/English) Speech-to-Text API "
        "powered by Google Gemini Live API / faster-whisper and PostgreSQL."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_origin_regex=settings.CORS_ORIGIN_REGEX or None,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(transcriptions_router)
app.include_router(gemini_live_router)
app.include_router(stt_http_router)
if ws_router is not None:
    app.include_router(ws_router)


@app.get("/", tags=["health"])
def root() -> dict:
    """Root endpoint pointing to health and OpenAPI documentation."""
    return {"status": "ok", "app": settings.APP_NAME, "health": "/health", "docs": "/docs"}


@app.get("/health", tags=["health"])
def health_check() -> dict:
    """Health check endpoint reporting active STT mode and capabilities."""
    stt = get_stt_service()
    provider = settings.effective_stt_provider
    websocket_supported = ws_router is not None and provider == "local"

    if provider == "gemini":
        stt_mode = "gemini_live"
        model_name = settings.GEMINI_LIVE_MODEL
        model_loaded = True
    elif provider == "groq":
        stt_mode = "groq_http"
        model_name = settings.GROQ_WHISPER_MODEL
        model_loaded = True
    else:
        stt_mode = "local_ws"
        model_name = settings.WHISPER_MODEL_SIZE
        model_loaded = stt.is_loaded

    return {
        "status": "ok",
        "app": settings.APP_NAME,
        "stt_mode": stt_mode,
        "websocket_supported": websocket_supported,
        "gemini_configured": bool(settings.GEMINI_API_KEY.strip()),
        "groq_configured": bool(settings.GROQ_API_KEY.strip()),
        "whisper_model": model_name,
        "model_loaded": model_loaded,
    }
