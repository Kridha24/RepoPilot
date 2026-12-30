"""SQLAlchemy ORM models for repositories, indexed commits, and code chunks."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    Computed,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from repopilot.config import get_settings


def _utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    """Declarative base for RepoPilot tables."""


class Repository(Base):
    """Tracked GitHub repository."""

    __tablename__ = "repositories"
    __table_args__ = (UniqueConstraint("owner", "name", name="uq_repo_owner_name"),)

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    owner: Mapped[str] = mapped_column(String(255), nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    url: Mapped[str] = mapped_column(Text, nullable=False)
    indexing_status: Mapped[str] = mapped_column(String(32), nullable=False, default="idle")
    latest_commit_sha: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    indexed_files_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    indexed_chunks_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    last_metrics: Mapped[dict[str, object]] = mapped_column(JSONB, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_utcnow,
        onupdate=_utcnow,
    )

    commits: Mapped[list[IndexedCommit]] = relationship(
        back_populates="repository",
        cascade="all, delete-orphan",
    )
    conversations: Mapped[list[RagConversation]] = relationship(
        back_populates="repository",
        cascade="all, delete-orphan",
    )


class IndexedCommit(Base):
    """Snapshot of a repository at a specific commit SHA."""

    __tablename__ = "indexed_commits"
    __table_args__ = (
        UniqueConstraint(
            "repo_id",
            "commit_sha",
            "embedding_model",
            name="uq_repo_commit_model",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    repo_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("repositories.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    commit_sha: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    embedding_model: Mapped[str] = mapped_column(String(255), nullable=False)
    embedding_dim: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending")
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    indexed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    repository: Mapped[Repository] = relationship(back_populates="commits")
    chunks: Mapped[list[CodeChunk]] = relationship(
        back_populates="indexed_commit",
        cascade="all, delete-orphan",
    )


_EMBEDDING_DIM = get_settings().embedding_dim


class CodeChunk(Base):
    """AST-level code chunk with both vector embedding and Postgres full-text vector."""

    __tablename__ = "code_chunks"
    __table_args__ = (
        Index("ix_code_chunks_fts_gin", "search_tsv", postgresql_using="gin"),
        Index(
            "ix_code_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
            postgresql_with={"m": 16, "ef_construction": 64},
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    indexed_commit_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("indexed_commits.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    file_path: Mapped[str] = mapped_column(Text, nullable=False, index=True)
    symbol_name: Mapped[str] = mapped_column(String(512), nullable=False)
    symbol_type: Mapped[str] = mapped_column(String(64), nullable=False)
    start_line: Mapped[int] = mapped_column(Integer, nullable=False)
    end_line: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(_EMBEDDING_DIM), nullable=False)
    search_tsv: Mapped[str] = mapped_column(
        TSVECTOR,
        Computed(
            "to_tsvector('english', coalesce(file_path, '') || ' ' || "
            "coalesce(symbol_name, '') || ' ' || coalesce(content, ''))",
            persisted=True,
        ),
    )

    indexed_commit: Mapped[IndexedCommit] = relationship(back_populates="chunks")


class AgentRun(Base):
    """Persisted record of an issue investigation run."""

    __tablename__ = "agent_runs"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="queued", index=True)
    issue_url: Mapped[str] = mapped_column(Text, nullable=False)
    issue_title: Mapped[str] = mapped_column(Text, nullable=False, default="")
    commit_sha: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    retry_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    budget_exceeded: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    sandbox_executed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    tests_passed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    total_prompt_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_completion_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_cost_usd: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    total_duration_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    candidate_files: Mapped[list[dict[str, object]]] = mapped_column(JSONB, default=list)
    root_cause_explanation: Mapped[str] = mapped_column(Text, nullable=False, default="")
    citations: Mapped[list[dict[str, object]]] = mapped_column(JSONB, default=list)
    proposed_diff: Mapped[str] = mapped_column(Text, nullable=False, default="")
    modified_files: Mapped[list[str]] = mapped_column(JSONB, default=list)
    test_output: Mapped[str] = mapped_column(Text, nullable=False, default="")
    review_feedback: Mapped[str] = mapped_column(Text, nullable=False, default="")
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    steps: Mapped[list[AgentStep]] = relationship(
        back_populates="run",
        cascade="all, delete-orphan",
        order_by="AgentStep.step_index",
    )


class AgentStep(Base):
    """Persisted step telemetry entry for an `AgentRun`."""

    __tablename__ = "agent_steps"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    run_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("agent_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    step_index: Mapped[int] = mapped_column(Integer, nullable=False)
    node_name: Mapped[str] = mapped_column(String(64), nullable=False)
    duration_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    prompt_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    cost_usd: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    input_summary: Mapped[dict[str, object]] = mapped_column(JSONB, default=dict)
    output_summary: Mapped[dict[str, object]] = mapped_column(JSONB, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    run: Mapped[AgentRun] = relationship(back_populates="steps")


class SchemaMigration(Base):
    """Versioned non-destructive database migration ledger."""

    __tablename__ = "schema_migrations"

    version: Mapped[str] = mapped_column(String(64), primary_key=True)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    applied_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class RagConversation(Base):
    """Persisted RAG Q&A conversation scoped to an indexed repository."""

    __tablename__ = "rag_conversations"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    repo_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("repositories.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    commit_sha: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    title: Mapped[str] = mapped_column(String(255), nullable=False, default="Repository Q&A")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_utcnow,
        onupdate=_utcnow,
    )

    repository: Mapped[Repository] = relationship(back_populates="conversations")
    messages: Mapped[list[RagMessage]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="RagMessage.created_at",
    )


class RagMessage(Base):
    """Single user or assistant turn inside a `RagConversation`."""

    __tablename__ = "rag_messages"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("rag_conversations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    role: Mapped[str] = mapped_column(String(32), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    citations: Mapped[list[dict[str, object]]] = mapped_column(JSONB, default=list)
    metrics: Mapped[dict[str, object]] = mapped_column(JSONB, default=dict)
    insufficient_evidence: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    conversation: Mapped[RagConversation] = relationship(back_populates="messages")
