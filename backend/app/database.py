"""Database engine, session factory and declarative base (SQLAlchemy).

SQLite is the local prototype database. Switching to PostgreSQL is a matter of
setting ``PREDICTIQ_DATABASE_URL``; all code uses the ORM.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Generator

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from .config import get_settings

_engine: Engine | None = None


def utcnow() -> datetime:
    """Naive UTC timestamp (stored consistently in every table)."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Base(DeclarativeBase):
    pass


def get_engine() -> Engine:
    global _engine
    if _engine is None:
        settings = get_settings()
        url = settings.database_url
        if url.startswith("sqlite"):
            connect_args = {"check_same_thread": False, "timeout": 30}
        else:
            connect_args = {}
        _engine = create_engine(url, connect_args=connect_args, pool_pre_ping=True, future=True)

        if url.startswith("sqlite"):

            @event.listens_for(_engine, "connect")
            def _set_sqlite_pragmas(dbapi_connection, _connection_record):  # pragma: no cover - driver hook
                cursor = dbapi_connection.cursor()
                cursor.execute("PRAGMA journal_mode=WAL")
                cursor.execute("PRAGMA busy_timeout=30000")
                cursor.execute("PRAGMA foreign_keys=ON")
                cursor.close()

    return _engine


def SessionLocal() -> Session:
    """Create a new database session."""
    factory = sessionmaker(bind=get_engine(), autoflush=False, expire_on_commit=False, future=True)
    return factory()


def reset_engine() -> None:
    """Dispose the engine (used by tests that switch databases)."""
    global _engine
    if _engine is not None:
        _engine.dispose()
    _engine = None


def init_db() -> None:
    """Create all tables for the prototype. Alembic manages production migrations."""
    from .models import orm  # noqa: F401  (register mappers)

    Base.metadata.create_all(bind=get_engine())


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
