"""Creates the database connection and hands out sessions.

Why this file exists: the rest of the code never builds its own connection. It
calls `get_session()`, so switching SQLite -> PostgreSQL is only a change of the
DATABASE_URL environment variable.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from inventory_ai import config
from inventory_ai.db.models import Base


def make_engine(url: str | None = None) -> Engine:
    """Build an engine for `url` (default: config.DATABASE_URL)."""
    url = url or config.DATABASE_URL
    connect_args = {}
    if url.startswith("sqlite"):
        # Streamlit runs callbacks on several threads; SQLite must allow that.
        connect_args["check_same_thread"] = False
        # SQLite allows one writer at a time. Under load (API + audit log) a second writer waits up to
        # 30 s for the lock instead of failing at once with "database is locked".
        connect_args["timeout"] = 30
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    return create_engine(url, connect_args=connect_args, pool_pre_ping=True)


engine: Engine = make_engine()
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


def init_db(bind: Engine | None = None) -> None:
    """Create every table that does not exist yet."""
    Base.metadata.create_all(bind or engine)


@contextmanager
def get_session() -> Iterator[Session]:
    """`with get_session() as s:` -> commits on success, rolls back on error."""
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
