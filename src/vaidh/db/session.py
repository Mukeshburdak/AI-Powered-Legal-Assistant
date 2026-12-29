"""SQLAlchemy engine, session factory, and Alembic migration runner."""

from __future__ import annotations

import pathlib
from typing import Iterator

from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig
from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[3]


def create_db_engine(
    database_url: str,
    *,
    pool_size: int | None = None,
    max_overflow: int | None = None,
    pool_timeout: int | None = None,
    pool_recycle: int = 1800,
) -> Engine:
    """Create a configured SQLAlchemy engine supporting PostgreSQL and SQLite."""
    is_sqlite = database_url.startswith("sqlite")
    connect_args = {"check_same_thread": False} if is_sqlite else {}
    engine_kwargs: dict[str, object] = {
        "connect_args": connect_args,
        "pool_pre_ping": not is_sqlite,
        "future": True,
    }
    if not is_sqlite:
        if pool_size is not None:
            engine_kwargs["pool_size"] = max(1, int(pool_size))
        if max_overflow is not None:
            engine_kwargs["max_overflow"] = max(0, int(max_overflow))
        if pool_timeout is not None:
            engine_kwargs["pool_timeout"] = max(1, int(pool_timeout))
        engine_kwargs["pool_recycle"] = max(60, int(pool_recycle))

    engine = create_engine(database_url, **engine_kwargs)
    if is_sqlite:
        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA busy_timeout=5000")
            cursor.close()
    return engine


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False, class_=Session)


def get_session_iter(session_factory: sessionmaker[Session]) -> Iterator[Session]:
    db = session_factory()
    try:
        yield db
    finally:
        db.close()


def run_migrations(database_url: str, project_root: pathlib.Path | None = None) -> None:
    """Run Alembic migrations programmatically to head for the supplied database_url."""
    root = project_root or PROJECT_ROOT
    ini_path = root / "alembic.ini"
    cfg = AlembicConfig(str(ini_path))
    cfg.set_main_option("script_location", str(root / "alembic"))
    cfg.set_main_option("sqlalchemy.url", database_url)
    cfg.attributes["database_url"] = database_url
    alembic_command.upgrade(cfg, "head")
