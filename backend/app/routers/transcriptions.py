"""REST CRUD and export endpoints for stored transcriptions."""

import json
import math
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy import asc, desc, func, or_, select
from sqlalchemy.orm import Session

from app.db import get_db
from app.models import Transcription, default_transcription_title
from app.schemas import (
    TranscriptionCreate,
    TranscriptionListResponse,
    TranscriptionRead,
    TranscriptionUpdate,
)

router = APIRouter(prefix="/api/transcriptions", tags=["transcriptions"])


@router.post(
    "",
    response_model=TranscriptionRead,
    status_code=status.HTTP_201_CREATED,
    summary="Create a transcription record manually",
)
def create_transcription(
    payload: TranscriptionCreate,
    db: Session = Depends(get_db),
) -> Transcription:
    """Create and persist a new transcription entry."""
    record = Transcription(
        title=payload.title or default_transcription_title(),
        text=payload.text,
        detected_language=payload.detected_language,
        confidence=payload.confidence,
        duration_seconds=payload.duration_seconds,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


@router.get(
    "",
    response_model=TranscriptionListResponse,
    summary="List transcriptions with search, filtering, sorting, and pagination",
)
def list_transcriptions(
    page: int = Query(default=1, ge=1, description="1-based page number"),
    page_size: int = Query(default=10, ge=1, le=100, description="Items per page"),
    q: Optional[str] = Query(default=None, description="Search query against title and text"),
    language: Optional[str] = Query(default=None, description="Filter by detected_language"),
    sort: Literal["desc", "asc"] = Query(default="desc", description="Sort direction by created_at"),
    db: Session = Depends(get_db),
) -> TranscriptionListResponse:
    """Return a paginated, filtered list of transcriptions."""
    filters = []

    if q and q.strip():
        pattern = f"%{q.strip()}%"
        filters.append(
            or_(
                Transcription.text.ilike(pattern),
                Transcription.title.ilike(pattern),
            )
        )

    if language and language.strip() and language.strip().lower() != "all":
        filters.append(Transcription.detected_language == language.strip().lower())

    count_stmt = select(func.count()).select_from(Transcription)
    data_stmt = select(Transcription)

    if filters:
        count_stmt = count_stmt.where(*filters)
        data_stmt = data_stmt.where(*filters)

    order_col = desc(Transcription.created_at) if sort == "desc" else asc(Transcription.created_at)
    order_id = desc(Transcription.id) if sort == "desc" else asc(Transcription.id)

    total = db.scalar(count_stmt) or 0
    total_pages = max(1, math.ceil(total / page_size)) if total > 0 else 1

    offset = (page - 1) * page_size
    items = list(
        db.scalars(
            data_stmt.order_by(order_col, order_id).offset(offset).limit(page_size)
        ).all()
    )

    return TranscriptionListResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )


@router.get(
    "/{transcription_id}",
    response_model=TranscriptionRead,
    summary="Get a single transcription by ID",
)
def get_transcription(
    transcription_id: int,
    db: Session = Depends(get_db),
) -> Transcription:
    """Fetch a transcription record by primary key."""
    record = db.get(Transcription, transcription_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Transcription {transcription_id} not found",
        )
    return record


@router.put(
    "/{transcription_id}",
    response_model=TranscriptionRead,
    summary="Update a transcription's title or text",
)
def update_transcription(
    transcription_id: int,
    payload: TranscriptionUpdate,
    db: Session = Depends(get_db),
) -> Transcription:
    """Update title, text, or language metadata of an existing transcription."""
    record = db.get(Transcription, transcription_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Transcription {transcription_id} not found",
        )

    update_data = payload.model_dump(exclude_unset=True)
    if not update_data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one field (title, text, detected_language) must be provided",
        )

    for field, value in update_data.items():
        setattr(record, field, value)

    db.add(record)
    db.commit()
    db.refresh(record)
    return record


@router.delete(
    "/{transcription_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a transcription by ID",
)
def delete_transcription(
    transcription_id: int,
    db: Session = Depends(get_db),
) -> Response:
    """Permanently delete a transcription record."""
    record = db.get(Transcription, transcription_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Transcription {transcription_id} not found",
        )
    db.delete(record)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get(
    "/{transcription_id}/export",
    summary="Export a transcription as plain text or JSON",
)
def export_transcription(
    transcription_id: int,
    format: Literal["txt", "json"] = Query(default="txt"),
    db: Session = Depends(get_db),
) -> Response:
    """Download a transcription as a .txt or .json file."""
    record = db.get(Transcription, transcription_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Transcription {transcription_id} not found",
        )

    if format == "json":
        payload = TranscriptionRead.model_validate(record).model_dump(mode="json")
        return Response(
            content=json.dumps(payload, ensure_ascii=False, indent=2),
            media_type="application/json; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="transcription-{record.id}.json"'
            },
        )

    lines = [
        f"Title: {record.title}",
        f"Language: {record.detected_language or 'unknown'}",
        f"Duration: {record.duration_seconds:.2f}s",
        f"Confidence: {record.confidence if record.confidence is not None else 'N/A'}",
        f"Created: {record.created_at.isoformat()}",
        "",
        record.text,
        "",
    ]
    return Response(
        content="\n".join(lines),
        media_type="text/plain; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="transcription-{record.id}.txt"'
        },
    )
