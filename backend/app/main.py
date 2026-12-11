"""FastAPI application entrypoint with lifecycle management and routers."""

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.db import Base, engine
from app.routers.transcriptions import router as transcriptions_router
from app.routers.ws import router as ws_router
from app.services.stt import get_stt_service

settings = get_settings()

logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize DB tables (for local/dev) and preload the Whisper model if enabled."""
    Base.metadata.create_all(bind=engine)

    if settings.LOAD_MODEL_ON_STARTUP:
        stt = get_stt_service()
        logger.info("Preloading Whisper model '%s' at startup...", settings.WHISPER_MODEL_SIZE)
        await asyncio.to_thread(stt.load_model)

    yield


app = FastAPI(
    title=settings.APP_NAME,
    version="1.0.0",
    description=(
        "Real-time multilingual (Hinglish/Hindi/English) Speech-to-Text API "
        "powered by faster-whisper and PostgreSQL."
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
app.include_router(ws_router)


@app.get("/", tags=["health"])
def root() -> dict:
    """Root endpoint pointing to health and OpenAPI documentation."""
    return {"status": "ok", "app": settings.APP_NAME, "health": "/health", "docs": "/docs"}


@app.get("/health", tags=["health"])
def health_check() -> dict:
    """Health check endpoint for container orchestration and readiness probes."""
    stt = get_stt_service()
    return {
        "status": "ok",
        "app": settings.APP_NAME,
        "whisper_model": settings.WHISPER_MODEL_SIZE,
        "model_loaded": stt.is_loaded,
    }
