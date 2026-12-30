"""SQLAlchemy engine setup and pgvector extension initialization."""

from __future__ import annotations

from typing import Any

from pgvector.psycopg import register_vector
from sqlalchemy import Engine, create_engine, event, text

from repopilot.db.models import Base


def create_db_engine(database_url: str, *, echo: bool = False) -> Engine:
    """Create a SQLAlchemy engine configured for psycopg3 and pgvector."""
    engine = create_engine(database_url, echo=echo, pool_pre_ping=True)

    @event.listens_for(engine, "connect")
    def _on_connect(dbapi_connection: Any, connection_record: Any) -> None:
        del connection_record
        register_vector(dbapi_connection)

    return engine


def init_db(engine: Engine) -> None:
    """Enable pgvector and create tables and indexes if they do not exist."""
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        Base.metadata.create_all(conn)
