"""SQLAlchemy engine setup, pgvector extension init, and non-destructive migrations."""

from __future__ import annotations

import re
from typing import Any

import psycopg
from pgvector.psycopg import register_vector
from pgvector.sqlalchemy import Vector
from sqlalchemy import Engine, create_engine, event, inspect, text

from repopilot.db.models import Base, CodeChunk

_VECTOR_DIM_RE = re.compile(r"vector\((\d+)\)")


class EmbeddingDimensionMismatchError(RuntimeError):
    """Raised when configured embedding dimension conflicts with the DB vector column."""


_NON_DESTRUCTIVE_MIGRATIONS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "001_repo_rag_status_columns",
        "Add RAG indexing status and metrics columns to repositories table",
        (
            "ALTER TABLE repositories ADD COLUMN IF NOT EXISTS "
            "indexing_status VARCHAR(32) NOT NULL DEFAULT 'idle'",
            "ALTER TABLE repositories ADD COLUMN IF NOT EXISTS "
            "latest_commit_sha VARCHAR(64) NOT NULL DEFAULT ''",
            "ALTER TABLE repositories ADD COLUMN IF NOT EXISTS "
            "indexed_files_count INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE repositories ADD COLUMN IF NOT EXISTS "
            "indexed_chunks_count INTEGER NOT NULL DEFAULT 0",
            "ALTER TABLE repositories ADD COLUMN IF NOT EXISTS last_error TEXT",
            "ALTER TABLE repositories ADD COLUMN IF NOT EXISTS "
            "last_metrics JSONB NOT NULL DEFAULT '{}'::jsonb",
            "ALTER TABLE repositories ADD COLUMN IF NOT EXISTS "
            "updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()",
        ),
    ),
    (
        "002_code_chunks_dedup_index",
        "Deduplicate identical commit chunk spans and enforce unique commit span index",
        (
            "DELETE FROM code_chunks a USING code_chunks b "
            "WHERE a.ctid < b.ctid "
            "AND a.indexed_commit_id = b.indexed_commit_id "
            "AND a.file_path = b.file_path "
            "AND a.symbol_name = b.symbol_name "
            "AND a.start_line = b.start_line "
            "AND a.end_line = b.end_line",
            "CREATE UNIQUE INDEX IF NOT EXISTS uq_code_chunks_commit_span "
            "ON code_chunks (indexed_commit_id, file_path, symbol_name, start_line, end_line)",
        ),
    ),
)


def create_db_engine(database_url: str, *, echo: bool = False) -> Engine:
    """Create a SQLAlchemy engine configured for psycopg3 and pgvector."""
    engine = create_engine(database_url, echo=echo, pool_pre_ping=True)

    @event.listens_for(engine, "connect")
    def _on_connect(dbapi_connection: Any, connection_record: Any) -> None:
        del connection_record
        try:
            register_vector(dbapi_connection)
        except psycopg.ProgrammingError as exc:
            # On a brand-new DB before `init_db()` runs `CREATE EXTENSION vector`,
            # the vector type does not exist yet; allow bootstrap connection to proceed.
            if "vector type not found" not in str(exc):
                raise

    return engine


def get_code_chunks_vector_dim(engine: Engine) -> int | None:
    """Inspect the existing PostgreSQL `code_chunks.embedding` vector dimension, if present."""
    with engine.connect() as conn:
        raw_type = conn.execute(
            text(
                "SELECT format_type(a.atttypid, a.atttypmod) "
                "FROM pg_attribute a "
                "JOIN pg_class c ON a.attrelid = c.oid "
                "JOIN pg_namespace n ON c.relnamespace = n.oid "
                "WHERE n.nspname = 'public' AND c.relname = 'code_chunks' "
                "AND a.attname = 'embedding' AND NOT a.attisdropped"
            )
        ).scalar()
    if not raw_type:
        return None
    match = _VECTOR_DIM_RE.search(str(raw_type))
    return int(match.group(1)) if match else None


def check_compatible_embedding_dim(engine: Engine, expected_dim: int) -> None:
    """Raise an actionable error if PostgreSQL `code_chunks.embedding` dimension differs."""
    actual_dim = get_code_chunks_vector_dim(engine)
    if actual_dim is not None and actual_dim != expected_dim:
        raise EmbeddingDimensionMismatchError(
            f"Database column code_chunks.embedding uses vector({actual_dim}), "
            f"but the active embedder outputs {expected_dim} dimensions. "
            "Use a matching EMBEDDING_DIM / embedding model or provision a fresh database schema."
        )


def _apply_non_destructive_migrations(engine: Engine) -> list[str]:
    """Run any unapplied idempotent schema migrations without dropping existing tables/data."""
    applied: list[str] = []
    with engine.begin() as conn:
        existing_versions = {
            row[0] for row in conn.execute(text("SELECT version FROM schema_migrations")).all()
        }
        for version, description, statements in _NON_DESTRUCTIVE_MIGRATIONS:
            if version in existing_versions:
                continue
            for stmt in statements:
                conn.execute(text(stmt))
            conn.execute(
                text(
                    "INSERT INTO schema_migrations (version, description, applied_at) "
                    "VALUES (:version, :description, NOW()) ON CONFLICT (version) DO NOTHING"
                ),
                {"version": version, "description": description},
            )
            applied.append(version)
    return applied


def init_db(engine: Engine, *, embedding_dim: int | None = None) -> list[str]:
    """Enable pgvector, create missing tables safely, and apply non-destructive migrations."""
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))

    # Recycle connections created before `vector` existed so `register_vector` attaches cleanly.
    engine.dispose()

    inspector = inspect(engine)
    has_code_chunks = inspector.has_table("code_chunks")
    if not has_code_chunks and embedding_dim is not None:
        CodeChunk.__table__.c.embedding.type = Vector(embedding_dim)

    with engine.begin() as conn:
        Base.metadata.create_all(conn)

    if embedding_dim is not None:
        check_compatible_embedding_dim(engine, embedding_dim)

    return _apply_non_destructive_migrations(engine)
