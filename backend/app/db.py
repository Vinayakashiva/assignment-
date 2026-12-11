"""SQLAlchemy 2.0 database engine, session management, and declarative base."""

import os
import threading
from typing import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker
from sqlalchemy.pool import NullPool

from app.config import get_settings


class Base(DeclarativeBase):
    """Base class for all ORM models."""


_tables_lock = threading.Lock()
_tables_initialized = False


def ensure_tables_created() -> None:
    """Ensure ORM tables exist (idempotent; helpful on serverless cold starts)."""
    global _tables_initialized
    if _tables_initialized:
        return
    with _tables_lock:
        if not _tables_initialized:
            import app.models  # noqa: F401 - register models on Base.metadata

            Base.metadata.create_all(bind=engine)
            _tables_initialized = True


def _build_engine(database_url: str):
    """Create SQLAlchemy engine with dialect- and serverless-appropriate pooling."""
    if database_url.startswith("sqlite"):
        return create_engine(
            database_url,
            connect_args={"check_same_thread": False},
            future=True,
        )
    if os.getenv("VERCEL"):
        # Avoid holding stale pooled connections across frozen serverless invocations.
        return create_engine(
            database_url,
            poolclass=NullPool,
            future=True,
        )
    return create_engine(
        database_url,
        pool_pre_ping=True,
        pool_size=10,
        max_overflow=20,
        future=True,
    )


settings = get_settings()
engine = _build_engine(settings.DATABASE_URL)
SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
    class_=Session,
)


def get_db() -> Generator[Session, None, None]:
    """Yield a scoped database session per request."""
    ensure_tables_created()
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
