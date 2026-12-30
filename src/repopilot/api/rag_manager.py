"""Bounded background indexing queue & repository RAG orchestration for FastAPI."""

from __future__ import annotations

import asyncio
import logging
import threading
import uuid
from dataclasses import asdict

from repopilot.api.errors import QueueFullError
from repopilot.config import Settings, get_settings
from repopilot.db.rag_store import (
    InMemoryRAGStore,
    RagConversationRecord,
    RagMessageRecord,
    RAGStore,
    RepositoryStatusRecord,
)
from repopilot.db.repository import ChunkStore
from repopilot.ingestion.git_client import parse_repo_url
from repopilot.ingestion.pipeline import ingest_repository
from repopilot.logging_config import run_id_var
from repopilot.providers.base import EmbeddingProvider, LLMProvider
from repopilot.providers.factory import create_embedding_provider, create_llm_provider
from repopilot.rag.service import RAGAnswerResult, RAGServiceError, RepositoryRAGService

logger = logging.getLogger("repopilot.api.rag")


class RepositoryConflictError(RuntimeError):
    """Raised when querying or listing files for a repository that is not yet indexed."""


class RepositoryNotFoundError(KeyError):
    """Raised when the requested repository or conversation does not exist."""


class RepositoryRAGManager:
    """Manages bounded async indexing jobs and cached per-worker RAG Q&A."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        chunk_store: ChunkStore,
        rag_store: RAGStore,
        embedder: EmbeddingProvider | None = None,
        llm: LLMProvider | None = None,
        max_queue_size: int = 32,
        worker_count: int = 2,
    ) -> None:
        self._settings = settings or get_settings()
        self._chunk_store = chunk_store
        self._rag_store = rag_store
        self._embedder = embedder
        self._llm = llm
        self._provider_lock = threading.Lock()
        self._rag_service: RepositoryRAGService | None = None

        self._max_queue_size = max_queue_size
        self._worker_count = worker_count
        self._queue: asyncio.Queue[tuple[str, str, str | None, bool]] = asyncio.Queue(
            maxsize=max_queue_size
        )
        self._workers: list[asyncio.Task[None]] = []
        self._started = False

    def _get_embedder(self) -> EmbeddingProvider:
        with self._provider_lock:
            if self._embedder is None:
                self._embedder = create_embedding_provider(self._settings)
            return self._embedder

    def _get_llm(self) -> LLMProvider:
        with self._provider_lock:
            if self._llm is None:
                self._llm = create_llm_provider(self._settings)
            return self._llm

    def _get_rag_service(self) -> RepositoryRAGService:
        with self._provider_lock:
            if self._embedder is None:
                self._embedder = create_embedding_provider(self._settings)
            if self._llm is None:
                self._llm = create_llm_provider(self._settings)
            if self._rag_service is None:
                self._rag_service = RepositoryRAGService(
                    store=self._chunk_store,
                    embedder=self._embedder,
                    llm=self._llm,
                    settings=self._settings,
                )
            return self._rag_service

    async def start(self) -> None:
        """Start background indexing workers."""
        if self._started:
            return
        self._started = True
        for idx in range(self._worker_count):
            task = asyncio.create_task(self._worker_loop(idx), name=f"repopilot-rag-worker-{idx}")
            self._workers.append(task)

    async def stop(self) -> None:
        """Cancel background indexing workers."""
        if not self._started:
            return
        for task in self._workers:
            task.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()
        self._started = False

    async def enqueue_index(
        self,
        *,
        repo_url: str,
        commit_sha: str | None = None,
        force_reindex: bool = False,
    ) -> RepositoryStatusRecord:
        """Validate repo URL, register queued status, and submit background indexing job."""
        if not self._started:
            await self.start()

        if self._queue.full():
            raise QueueFullError(
                f"Indexing queue is full (capacity={self._max_queue_size}); retry shortly."
            )

        info = parse_repo_url(repo_url)
        repo_id = str(
            self._chunk_store.get_or_create_repository(
                owner=info.owner,
                name=info.name,
                url=info.clone_url,
            )
        )
        if isinstance(self._rag_store, InMemoryRAGStore):
            self._rag_store.register_repository(
                repo_id=repo_id,
                owner=info.owner,
                name=info.name,
                repo_url=info.clone_url,
            )

        self._rag_store.set_repository_status(
            repo_id=repo_id,
            status="queued",
            commit_sha=commit_sha,
            error=None,
        )
        self._queue.put_nowait((repo_id, repo_url, commit_sha, force_reindex))
        logger.info(
            "Enqueued repository indexing",
            extra={"extra_fields": {"repo_id": repo_id, "queue_depth": self._queue.qsize()}},
        )
        status_rec = self._rag_store.get_repository_status(repo_id)
        assert status_rec is not None
        return status_rec

    async def _worker_loop(self, worker_id: int) -> None:
        while True:
            repo_id, repo_url, commit_sha, force_reindex = await self._queue.get()
            token = run_id_var.set(repo_id)
            try:
                logger.info(
                    "Worker starting repository indexing",
                    extra={"extra_fields": {"worker_id": worker_id, "repo_id": repo_id}},
                )
                await asyncio.to_thread(
                    self._run_index_sync,
                    repo_id,
                    repo_url,
                    commit_sha,
                    force_reindex,
                )
            finally:
                run_id_var.reset(token)
                self._queue.task_done()

    def _run_index_sync(
        self,
        repo_id: str,
        repo_url: str,
        commit_sha: str | None,
        force_reindex: bool,
    ) -> None:
        self._rag_store.set_repository_status(repo_id=repo_id, status="indexing", error=None)
        try:
            embedder = self._get_embedder()
            result = ingest_repository(
                repo_url,
                store=self._chunk_store,
                embedder=embedder,
                commit_sha=commit_sha,
                settings=self._settings,
                force_reindex=force_reindex,
            )
            metrics = {
                "clone_ms": result.clone_ms,
                "parse_ms": result.parse_ms,
                "embed_ms": result.embed_ms,
                "total_ms": result.total_ms,
                "peak_memory_mb": result.peak_memory_mb,
                "cache_hit_rate": result.cache_hit_rate,
                "chunks_reused": result.chunks_reused,
                "imports_extracted": result.imports_extracted,
                "embedding_tokens": result.embedding_tokens,
                "embedding_cost_usd": result.embedding_cost_usd,
                "already_indexed": result.already_indexed,
            }
            if result.already_indexed and result.indexed_commit_id is not None:
                chunks = self._chunk_store.list_chunks(indexed_commit_id=result.indexed_commit_id)
                file_count = len({c.file_path for c in chunks})
                chunk_count = len(chunks)
            else:
                file_count = result.files_indexed
                chunk_count = result.chunks_created

            self._rag_store.set_repository_status(
                repo_id=repo_id,
                status="ready",
                commit_sha=result.commit_sha,
                files_indexed=file_count,
                chunks_count=chunk_count,
                metrics=metrics,
                error=None,
            )
        except Exception as exc:
            logger.exception(
                "Repository indexing failed",
                extra={"extra_fields": {"repo_id": repo_id, "error": type(exc).__name__}},
            )
            self._rag_store.set_repository_status(
                repo_id=repo_id,
                status="failed",
                error=f"{type(exc).__name__}: {exc}"[:500],
            )

    def get_status(self, repo_id: str) -> RepositoryStatusRecord:
        rec = self._rag_store.get_repository_status(repo_id)
        if rec is None:
            raise RepositoryNotFoundError(f"Repository '{repo_id}' not found.")
        return rec

    def list_indexed_files(self, repo_id: str) -> tuple[str, list[dict[str, object]]]:
        status_rec = self.get_status(repo_id)
        latest = self._chunk_store.get_latest_ready_commit(repo_id=uuid.UUID(repo_id))
        if latest is None:
            raise RepositoryConflictError(
                f"Repository '{repo_id}' has not completed indexing (status={status_rec.status})."
            )
        commit_id, commit_sha = latest
        chunks = self._chunk_store.list_chunks(indexed_commit_id=commit_id)
        by_file: dict[str, dict[str, object]] = {}
        for ch in chunks:
            entry = by_file.setdefault(
                ch.file_path,
                {
                    "file_path": ch.file_path,
                    "chunk_count": 0,
                    "total_tokens": 0,
                    "symbols": [],
                },
            )
            entry["chunk_count"] = int(entry["chunk_count"]) + 1  # type: ignore[arg-type]
            entry["total_tokens"] = int(entry["total_tokens"]) + ch.token_count  # type: ignore[arg-type]
            symbols_list = entry["symbols"]
            assert isinstance(symbols_list, list)
            symbols_list.append(
                {
                    "symbol_name": ch.symbol_name,
                    "symbol_type": ch.symbol_type,
                    "start_line": ch.start_line,
                    "end_line": ch.end_line,
                }
            )
        return commit_sha, list(by_file.values())

    def get_indexed_file_content(
        self,
        repo_id: str,
        file_path: str,
    ) -> tuple[str, str, int, int, int]:
        """Return stored code content and line span for an indexed file."""
        clean_path = file_path.strip().lstrip("/")
        if not clean_path or ".." in clean_path.split("/"):
            raise RepositoryNotFoundError("Invalid file path.")
        status_rec = self.get_status(repo_id)
        latest = self._chunk_store.get_latest_ready_commit(repo_id=uuid.UUID(repo_id))
        if latest is None:
            raise RepositoryConflictError(
                f"Repository '{repo_id}' has not completed indexing (status={status_rec.status})."
            )
        commit_id, commit_sha = latest
        chunks = [
            ch
            for ch in self._chunk_store.list_chunks(indexed_commit_id=commit_id)
            if ch.file_path == clean_path
        ]
        if not chunks:
            raise RepositoryNotFoundError(
                f"Indexed file '{clean_path}' was not found in repository '{repo_id}'."
            )
        chunks.sort(key=lambda c: (c.start_line, c.end_line))
        combined = "\n\n".join(c.content for c in chunks)
        return (
            commit_sha,
            combined,
            chunks[0].start_line,
            max(c.end_line for c in chunks),
            len(chunks),
        )

    async def chat(
        self,
        *,
        repo_id: str,
        question: str,
        conversation_id: str | None = None,
        commit_sha: str | None = None,
        mode: str = "hybrid",
        use_rerank: bool = False,
        max_context_tokens: int | None = None,
        language: str = "auto",
    ) -> tuple[str, RAGAnswerResult]:
        """Answer a repository question without re-indexing and persist conversation turns."""
        self.get_status(repo_id)
        try:
            conv = self._rag_store.get_or_create_conversation(
                repo_id=repo_id,
                conversation_id=conversation_id,
                commit_sha=commit_sha or "",
                title=question[:120],
            )
        except KeyError as exc:
            raise RepositoryNotFoundError(str(exc)) from exc

        history = [(m.role, m.content) for m in conv.messages[-4:]]
        rag_service = self._get_rag_service()

        try:
            answer_res = await asyncio.to_thread(
                rag_service.ask,
                repo_id=repo_id,
                question=question,
                commit_sha=commit_sha,
                mode=mode,  # type: ignore[arg-type]
                use_rerank=use_rerank,
                max_context_tokens=max_context_tokens,
                language=language,  # type: ignore[arg-type]
                history=history,
            )
        except RAGServiceError as exc:
            msg = str(exc)
            if "no indexed commits" in msg.lower():
                raise RepositoryConflictError(msg) from exc
            raise

        self._rag_store.append_message(
            repo_id=repo_id,
            conversation_id=conv.conversation_id,
            message=RagMessageRecord(
                message_id=str(uuid.uuid4()),
                role="user",
                content=question,
            ),
        )
        self._rag_store.append_message(
            repo_id=repo_id,
            conversation_id=conv.conversation_id,
            message=RagMessageRecord(
                message_id=str(uuid.uuid4()),
                role="assistant",
                content=answer_res.answer,
                citations=answer_res.citations,
                metrics=asdict(answer_res.metrics),
                insufficient_evidence=answer_res.insufficient_evidence,
            ),
        )
        return conv.conversation_id, answer_res

    def list_conversations(self, repo_id: str) -> list[RagConversationRecord]:
        self.get_status(repo_id)
        return self._rag_store.list_conversations(repo_id)

    def delete_repository(self, repo_id: str) -> bool:
        deleted = self._rag_store.delete_repository(repo_id)
        if not deleted:
            raise RepositoryNotFoundError(f"Repository '{repo_id}' not found.")
        return True
