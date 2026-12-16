"""Application configuration loaded from environment variables."""

import os
from functools import lru_cache
from typing import List

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_database_url() -> str:
    """Resolve DATABASE_URL with fallback to Vercel/Neon POSTGRES_URL."""
    return (
        os.getenv("DATABASE_URL")
        or os.getenv("POSTGRES_URL")
        or "postgresql+psycopg2://postgres:postgres@localhost:5432/speech_to_text"
    )


class Settings(BaseSettings):
    """Typed application settings backed by environment variables / .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "Speech to Text"
    APP_ENV: str = "development"
    LOG_LEVEL: str = "INFO"

    DATABASE_URL: str = Field(default_factory=_default_database_url)

    @field_validator("DATABASE_URL", mode="before")
    @classmethod
    def normalize_database_url(cls, value: str) -> str:
        """Normalize Neon/Render 'postgres://' or 'postgresql://' URLs to psycopg2."""
        if not value or not isinstance(value, str):
            value = _default_database_url()
        value = value.strip()
        if value.startswith("postgres://"):
            return "postgresql+psycopg2://" + value[len("postgres://") :]
        if value.startswith("postgresql://"):
            return "postgresql+psycopg2://" + value[len("postgresql://") :]
        return value

    def model_post_init(self, __context) -> None:
        self.DATABASE_URL = self.normalize_database_url(self.DATABASE_URL)

    # STT provider ("auto" | "gemini" | "groq" | "local")
    STT_PROVIDER: str = "auto"

    # Google Gemini Live API settings (no GPU needed; free tier via Google AI Studio)
    GEMINI_API_KEY: str = ""
    GEMINI_LIVE_MODEL: str = "gemini-transcribe-live-1"
    GEMINI_API_VERSION: str = "v1alpha"

    # Optional Groq Whisper HTTP fallback
    GROQ_API_KEY: str = ""
    GROQ_WHISPER_MODEL: str = "whisper-large-v3-turbo"

    # faster-whisper local settings
    WHISPER_MODEL_SIZE: str = "small"
    WHISPER_DEVICE: str = "auto"  # "auto" | "cpu" | "cuda"
    WHISPER_COMPUTE_TYPE: str = "auto"  # "auto" | "int8" | "float16" | "float32"
    WHISPER_BEAM_SIZE: int = 3
    WHISPER_INITIAL_PROMPT: str = (
        "Haan, main kal meeting mein aaunga, but pehle project update bhejna hai. "
        "Please share the deck once it is ready."
    )
    LOAD_MODEL_ON_STARTUP: bool = True

    # Real-time VAD & streaming buffer tuning
    SAMPLE_RATE: int = 16000
    VAD_SILENCE_MS: int = 700
    PARTIAL_INTERVAL_MS: int = 1200
    MIN_SPEECH_MS: int = 400
    MAX_BUFFER_SECONDS: int = 30

    # CORS
    CORS_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000"
    CORS_ORIGIN_REGEX: str = r"^https://[a-zA-Z0-9-]+\.vercel\.app$"

    @property
    def is_vercel(self) -> bool:
        return bool(os.getenv("VERCEL"))

    @property
    def effective_stt_provider(self) -> str:
        provider = self.STT_PROVIDER.lower().strip()
        if provider in ("gemini", "groq", "local"):
            return provider
        if self.GEMINI_API_KEY.strip():
            return "gemini"
        if self.GROQ_API_KEY.strip():
            return "groq"
        if self.is_vercel:
            return "gemini"
        return "local"

    @property
    def cors_origins_list(self) -> List[str]:
        """Parse comma-separated CORS origins."""
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
