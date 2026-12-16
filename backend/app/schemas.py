"""Pydantic v2 request and response schemas for the transcriptions API."""

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class TranscriptionCreate(BaseModel):
    """Payload for manually creating a transcription."""

    title: Optional[str] = Field(
        default=None,
        max_length=255,
        description="Optional title; defaults to 'Untitled - <timestamp>' if omitted.",
    )
    text: str = Field(..., min_length=1, description="Transcription text body.")
    detected_language: Optional[str] = Field(
        default=None,
        max_length=32,
        description="ISO language code such as 'en', 'hi', or 'mixed'.",
    )
    confidence: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Average transcription confidence between 0 and 1.",
    )
    duration_seconds: float = Field(
        default=0.0,
        ge=0.0,
        description="Audio duration in seconds.",
    )

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("text must not be empty or whitespace only")
        return stripped

    @field_validator("title")
    @classmethod
    def normalize_title(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        stripped = value.strip()
        return stripped if stripped else None


class TranscriptionUpdate(BaseModel):
    """Payload for updating an existing transcription."""

    title: Optional[str] = Field(default=None, min_length=1, max_length=255)
    text: Optional[str] = Field(default=None, min_length=1)
    detected_language: Optional[str] = Field(default=None, max_length=32)
    duration_seconds: Optional[float] = Field(default=None, ge=0.0)

    @field_validator("title")
    @classmethod
    def title_not_blank(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("title must not be blank")
        return stripped

    @field_validator("text")
    @classmethod
    def text_not_blank(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("text must not be blank")
        return stripped


class TranscriptionRead(BaseModel):
    """Serialized transcription record returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    text: str
    detected_language: Optional[str] = None
    confidence: Optional[float] = None
    duration_seconds: float
    created_at: datetime
    updated_at: datetime


class TranscriptionListResponse(BaseModel):
    """Paginated list of transcriptions."""

    items: List[TranscriptionRead]
    total: int
    page: int
    page_size: int
    total_pages: int
