"""Persistence store for repository RAG status and conversation history."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Literal, Protocol

from pydantic import BaseModel, Field
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session, selectinload

from repopilot.db.models import CodeChunk, IndexedCommit, RagConversation, RagMessage, Repository


def _utcnow() -> datetime:
    return datetime.now(UTC)


class RepositoryStatusRecord(BaseModel):
    """Status and telemetry snapshot for an indexed repository."""

    repo_id: str
    owner: str
    name: str
    repo_url: str
    status: str = "idle"
    commit_sha: str = ""
    embedding_model: str = ""
    embedding_dim: int = 0
    files_indexed: int = 0
    chunks_count: int = 0
    metrics: dict[str, object] = Field(default_factory=dict)
    error: str | None = None
    updated_at: datetime = Field(default_factory=_utcnow)


class RagCitationRecord(BaseModel):
    """Validated file/line/symbol citation backing a RAG answer."""

    file_path: str
    symbol_name: str = ""
    start_line: int
    end_line: int
    reason: str = ""


class RagMessageRecord(BaseModel):
    """Single user or assistant turn inside a RAG conversation."""

    message_id: str
    role: Literal["user", "assistant"]
    content: str
    citations: list[RagCitationRecord] = Field(default_factory=list)
    metrics: dict[str, object] = Field(default_factory=dict)
    insufficient_evidence: bool = False
    created_at: datetime = Field(default_factory=_utcnow)


class RagConversationRecord(BaseModel):
    """Conversation scoped to a single repository."""

    conversation_id: str
    repo_id: str
    commit_sha: str = ""
    title: str = "Repository Q&A"
    messages: list[RagMessageRecord] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=_utcnow)
    updated_at: datetime = Field(default_factory=_utcnow)


class RAGStore(Protocol):
    """Persistence contract for repository RAG status, deletion, and chat history."""

    def get_repository_status(self, repo_id: str) -> RepositoryStatusRecord | None:
        """Fetch repository status metadata or None."""
        ...

    def set_repository_status(
        self,
        *,
        repo_id: str,
        status: str,
        commit_sha: str | None = None,
        files_indexed: int | None = None,
        chunks_count: int | None = None,
        metrics: dict[str, object] | None = None,
        error: str | None = None,
    ) -> None:
        """Update repository indexing status and latest metrics."""
        ...

    def get_or_create_conversation(
        self,
        *,
        repo_id: str,
        conversation_id: str | None = None,
        commit_sha: str = "",
        title: str = "Repository Q&A",
    ) -> RagConversationRecord:
        """Load an existing repository conversation or create a new one."""
        ...

    def append_message(
        self,
        *,
        repo_id: str,
        conversation_id: str,
        message: RagMessageRecord,
    ) -> None:
        """Persist a message turn into a repository conversation."""
        ...

    def list_conversations(self, repo_id: str) -> list[RagConversationRecord]:
        """List all conversations for a repository ordered newest first."""
        ...

    def delete_repository(self, repo_id: str) -> bool:
        """Delete a repository and cascade its indexed commits, chunks, and conversations."""
        ...


class InMemoryRAGStore:
    """In-memory `RAGStore` synced cleanly with `InMemoryChunkStore` for tests."""

    def __init__(self, chunk_store: object | None = None) -> None:
        self._chunk_store = chunk_store
        self._repos: dict[str, RepositoryStatusRecord] = {}
        self._conversations: dict[str, RagConversationRecord] = {}

    def register_repository(
        self,
        *,
        repo_id: str,
        owner: str,
        name: str,
        repo_url: str,
    ) -> RepositoryStatusRecord:
        existing = self._repos.get(repo_id)
        if existing is not None:
            return existing
        rec = RepositoryStatusRecord(
            repo_id=repo_id,
            owner=owner,
            name=name,
            repo_url=repo_url,
        )
        self._repos[repo_id] = rec
        return rec

    def get_repository_status(self, repo_id: str) -> RepositoryStatusRecord | None:
        rec = self._repos.get(repo_id)
        if rec is not None:
            return rec.model_copy(deep=True)
        # Check chunk_store repositories if registered directly by ingestion
        if self._chunk_store is not None and hasattr(self._chunk_store, "repositories"):
            for (owner, name), uid in self._chunk_store.repositories.items():
                if str(uid) == repo_id:
                    return RepositoryStatusRecord(
                        repo_id=repo_id,
                        owner=owner,
                        name=name,
                        repo_url="",
                    )
        return None

    def set_repository_status(
        self,
        *,
        repo_id: str,
        status: str,
        commit_sha: str | None = None,
        files_indexed: int | None = None,
        chunks_count: int | None = None,
        metrics: dict[str, object] | None = None,
        error: str | None = None,
    ) -> None:
        rec = self._repos.get(repo_id)
        if rec is None:
            return
        rec.status = status
        if commit_sha is not None:
            rec.commit_sha = commit_sha
        if files_indexed is not None:
            rec.files_indexed = files_indexed
        if chunks_count is not None:
            rec.chunks_count = chunks_count
        if metrics is not None:
            rec.metrics = dict(metrics)
        rec.error = error
        rec.updated_at = _utcnow()

    def get_or_create_conversation(
        self,
        *,
        repo_id: str,
        conversation_id: str | None = None,
        commit_sha: str = "",
        title: str = "Repository Q&A",
    ) -> RagConversationRecord:
        if conversation_id and conversation_id in self._conversations:
            conv = self._conversations[conversation_id]
            if conv.repo_id != repo_id:
                raise KeyError("Conversation does not belong to this repository.")
            return conv.model_copy(deep=True)

        cid = str(uuid.uuid4())
        conv = RagConversationRecord(
            conversation_id=cid,
            repo_id=repo_id,
            commit_sha=commit_sha,
            title=title[:255] or "Repository Q&A",
        )
        self._conversations[cid] = conv
        return conv.model_copy(deep=True)

    def append_message(
        self,
        *,
        repo_id: str,
        conversation_id: str,
        message: RagMessageRecord,
    ) -> None:
        conv = self._conversations.get(conversation_id)
        if conv is None or conv.repo_id != repo_id:
            raise KeyError("Conversation not found for repository.")
        conv.messages.append(message.model_copy(deep=True))
        conv.updated_at = _utcnow()

    def list_conversations(self, repo_id: str) -> list[RagConversationRecord]:
        items = [
            c.model_copy(deep=True) for c in self._conversations.values() if c.repo_id == repo_id
        ]
        items.sort(key=lambda c: c.updated_at, reverse=True)
        return items

    def delete_repository(self, repo_id: str) -> bool:
        existed = repo_id in self._repos
        self._repos.pop(repo_id, None)
        for cid in [k for k, v in self._conversations.items() if v.repo_id == repo_id]:
            del self._conversations[cid]
        if self._chunk_store is not None and hasattr(self._chunk_store, "delete_repository"):
            deleted_chunks = self._chunk_store.delete_repository(uuid.UUID(repo_id))
            existed = existed or deleted_chunks
        return existed


class PostgresRAGStore:
    """PostgreSQL implementation of `RAGStore`."""

    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def get_repository_status(self, repo_id: str) -> RepositoryStatusRecord | None:
        try:
            uid = uuid.UUID(repo_id)
        except ValueError:
            return None

        with Session(self._engine) as session:
            repo = session.get(Repository, uid)
            if repo is None:
                return None

            latest_commit = session.scalar(
                select(IndexedCommit)
                .where(IndexedCommit.repo_id == uid)
                .order_by(IndexedCommit.indexed_at.desc())
                .limit(1)
            )
            file_count = repo.indexed_files_count
            chunk_count = repo.indexed_chunks_count
            emb_model = ""
            emb_dim = 0
            commit_sha = repo.latest_commit_sha
            if latest_commit is not None:
                emb_model = latest_commit.embedding_model
                emb_dim = latest_commit.embedding_dim
                if not commit_sha:
                    commit_sha = latest_commit.commit_sha
                if chunk_count == 0:
                    chunk_count = latest_commit.chunk_count
                if file_count == 0 and latest_commit.chunk_count > 0:
                    rows = session.scalars(
                        select(CodeChunk.file_path)
                        .where(CodeChunk.indexed_commit_id == latest_commit.id)
                        .distinct()
                    ).all()
                    file_count = len(rows)

            return RepositoryStatusRecord(
                repo_id=str(repo.id),
                owner=repo.owner,
                name=repo.name,
                repo_url=repo.url,
                status=repo.indexing_status,
                commit_sha=commit_sha,
                embedding_model=emb_model,
                embedding_dim=emb_dim,
                files_indexed=file_count,
                chunks_count=chunk_count,
                metrics=dict(repo.last_metrics or {}),
                error=repo.last_error,
                updated_at=repo.updated_at,
            )

    def set_repository_status(
        self,
        *,
        repo_id: str,
        status: str,
        commit_sha: str | None = None,
        files_indexed: int | None = None,
        chunks_count: int | None = None,
        metrics: dict[str, object] | None = None,
        error: str | None = None,
    ) -> None:
        uid = uuid.UUID(repo_id)
        with Session(self._engine) as session:
            repo = session.get(Repository, uid)
            if repo is None:
                return
            repo.indexing_status = status
            if commit_sha is not None:
                repo.latest_commit_sha = commit_sha
            if files_indexed is not None:
                repo.indexed_files_count = files_indexed
            if chunks_count is not None:
                repo.indexed_chunks_count = chunks_count
            if metrics is not None:
                repo.last_metrics = dict(metrics)
            repo.last_error = error
            repo.updated_at = _utcnow()
            session.commit()

    def get_or_create_conversation(
        self,
        *,
        repo_id: str,
        conversation_id: str | None = None,
        commit_sha: str = "",
        title: str = "Repository Q&A",
    ) -> RagConversationRecord:
        repo_uid = uuid.UUID(repo_id)
        with Session(self._engine) as session:
            if conversation_id:
                try:
                    conv_uid = uuid.UUID(conversation_id)
                except ValueError as exc:
                    raise KeyError("Invalid conversation ID.") from exc
                existing = session.scalar(
                    select(RagConversation)
                    .options(selectinload(RagConversation.messages))
                    .where(
                        RagConversation.id == conv_uid,
                        RagConversation.repo_id == repo_uid,
                    )
                )
                if existing is None:
                    raise KeyError("Conversation not found for repository.")
                return _conv_to_schema(existing)

            row = RagConversation(
                repo_id=repo_uid,
                commit_sha=commit_sha,
                title=title[:255] or "Repository Q&A",
            )
            session.add(row)
            session.commit()
            session.refresh(row)
            return RagConversationRecord(
                conversation_id=str(row.id),
                repo_id=str(row.repo_id),
                commit_sha=row.commit_sha,
                title=row.title,
                messages=[],
                created_at=row.created_at,
                updated_at=row.updated_at,
            )

    def append_message(
        self,
        *,
        repo_id: str,
        conversation_id: str,
        message: RagMessageRecord,
    ) -> None:
        repo_uid = uuid.UUID(repo_id)
        conv_uid = uuid.UUID(conversation_id)
        with Session(self._engine) as session:
            conv = session.scalar(
                select(RagConversation).where(
                    RagConversation.id == conv_uid,
                    RagConversation.repo_id == repo_uid,
                )
            )
            if conv is None:
                raise KeyError("Conversation not found for repository.")
            msg_row = RagMessage(
                id=uuid.UUID(message.message_id),
                conversation_id=conv_uid,
                role=message.role,
                content=message.content,
                citations=[c.model_dump() for c in message.citations],
                metrics=dict(message.metrics),
                insufficient_evidence=message.insufficient_evidence,
            )
            conv.updated_at = _utcnow()
            session.add(msg_row)
            session.commit()

    def list_conversations(self, repo_id: str) -> list[RagConversationRecord]:
        try:
            repo_uid = uuid.UUID(repo_id)
        except ValueError:
            return []
        with Session(self._engine) as session:
            rows = session.scalars(
                select(RagConversation)
                .options(selectinload(RagConversation.messages))
                .where(RagConversation.repo_id == repo_uid)
                .order_by(RagConversation.updated_at.desc())
            ).all()
            return [_conv_to_schema(row) for row in rows]

    def delete_repository(self, repo_id: str) -> bool:
        try:
            repo_uid = uuid.UUID(repo_id)
        except ValueError:
            return False
        with Session(self._engine) as session:
            repo = session.get(Repository, repo_uid)
            if repo is None:
                return False
            session.delete(repo)
            session.commit()
            return True


def _conv_to_schema(row: RagConversation) -> RagConversationRecord:
    return RagConversationRecord(
        conversation_id=str(row.id),
        repo_id=str(row.repo_id),
        commit_sha=row.commit_sha,
        title=row.title,
        messages=[
            RagMessageRecord(
                message_id=str(m.id),
                role=m.role,  # type: ignore[arg-type]
                content=m.content,
                citations=[RagCitationRecord(**c) for c in (m.citations or [])],
                metrics=dict(m.metrics or {}),
                insufficient_evidence=m.insufficient_evidence,
                created_at=m.created_at,
            )
            for m in row.messages
        ],
        created_at=row.created_at,
        updated_at=row.updated_at,
    )
