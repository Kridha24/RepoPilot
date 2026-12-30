"""Reusable Repository RAG Q&A service combining hybrid retrieval, context building & metrics."""

from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Literal

from repopilot.agent.prompts import extract_json_object
from repopilot.config import Settings, get_settings
from repopilot.db.rag_store import RagCitationRecord
from repopilot.db.repository import ChunkStore, StoredChunk
from repopilot.metrics import get_process_memory_mb
from repopilot.providers.base import EmbeddingProvider, EmbeddingResult, LLMProvider, TokenUsage
from repopilot.rag.citations import validate_citations
from repopilot.rag.context import build_rag_context
from repopilot.rag.prompts import build_rag_qa_messages, detect_response_language
from repopilot.retrieval.service import RetrievalConfig, retrieve_for_query


class RAGServiceError(RuntimeError):
    """Raised when RAG preconditions (e.g. unindexed repository or provider error) fail."""


@dataclass(frozen=True, slots=True)
class RAGPerformanceMetrics:
    """Granular latency, token, memory, and cache metrics for a RAG response."""

    retrieval_latency_ms: float = 0.0
    embed_query_ms: float = 0.0
    llm_latency_ms: float = 0.0
    total_response_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    memory_mb: float = 0.0
    gpu_memory_mb: float = 0.0
    cache_hit_rate: float = 0.0
    context_tokens_used: int = 0
    context_chunks_used: int = 0
    context_chunks_dropped: int = 0


@dataclass(frozen=True, slots=True)
class RAGAnswerResult:
    """Grounded answer produced by `RepositoryRAGService`."""

    repo_id: str
    commit_sha: str
    answer: str
    insufficient_evidence: bool
    language: Literal["en", "hinglish"]
    citations: list[RagCitationRecord] = field(default_factory=list)
    rejected_citations_count: int = 0
    retrieved_context_count: int = 0
    metrics: RAGPerformanceMetrics = field(default_factory=RAGPerformanceMetrics)


class _CachingQueryEmbedder:
    """Per-service LRU wrapper around an `EmbeddingProvider` to track cache hits & latency."""

    def __init__(
        self,
        inner: EmbeddingProvider,
        *,
        cache: OrderedDict[tuple[str, str], list[float]],
        lock: threading.Lock,
        max_entries: int = 128,
    ) -> None:
        self._inner = inner
        self._cache = cache
        self._lock = lock
        self._max_entries = max_entries
        self.model_name = inner.model_name
        self.dimension = inner.dimension
        self.cache_hits = 0
        self.cache_requests = 0
        self.embed_ms = 0.0

    def embed_texts(self, texts: list[str]) -> EmbeddingResult:
        if len(texts) == 1:
            key = (self.model_name, texts[0])
            self.cache_requests += 1
            with self._lock:
                cached = self._cache.get(key)
                if cached is not None:
                    self._cache.move_to_end(key)
                    self.cache_hits += 1
                    return EmbeddingResult(
                        vectors=[list(cached)],
                        model=self.model_name,
                        usage=TokenUsage(prompt_tokens=0, cost_usd=0.0),
                    )

        started = time.perf_counter()
        res = self._inner.embed_texts(texts)
        self.embed_ms += (time.perf_counter() - started) * 1000.0

        if len(texts) == 1 and res.vectors:
            key = (self.model_name, texts[0])
            with self._lock:
                self._cache[key] = list(res.vectors[0])
                self._cache.move_to_end(key)
                while len(self._cache) > self._max_entries:
                    self._cache.popitem(last=False)

        return res


class RepositoryRAGService:
    """Reusable hybrid RAG Q&A orchestrator scoped per indexed repository."""

    def __init__(
        self,
        *,
        store: ChunkStore,
        embedder: EmbeddingProvider,
        llm: LLMProvider,
        settings: Settings | None = None,
        max_query_cache_entries: int = 128,
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._llm = llm
        self._settings = settings or get_settings()
        self._query_cache: OrderedDict[tuple[str, str], list[float]] = OrderedDict()
        self._cache_lock = threading.Lock()
        self._max_cache_entries = max_query_cache_entries
        self._total_queries = 0
        self._total_cache_hits = 0

    def ask(
        self,
        *,
        repo_id: str,
        question: str,
        commit_sha: str | None = None,
        mode: Literal["vector", "keyword", "hybrid"] = "hybrid",
        use_rerank: bool = False,
        max_context_tokens: int | None = None,
        language: Literal["auto", "en", "hinglish"] = "auto",
        history: list[tuple[str, str]] | None = None,
    ) -> RAGAnswerResult:
        """Answer a repository question strictly from stored chunks without re-indexing."""
        overall_start = time.perf_counter()
        if not question.strip():
            raise RAGServiceError("Question must not be empty.")

        try:
            repo_uuid = uuid.UUID(repo_id)
        except ValueError as exc:
            raise RAGServiceError(f"Invalid repository ID '{repo_id}'.") from exc

        resolved_lang = detect_response_language(question, language)

        indexed_commit_id: uuid.UUID | None = None
        resolved_sha = commit_sha
        if commit_sha:
            indexed_commit_id = self._store.get_indexed_commit_id(
                repo_id=repo_uuid,
                commit_sha=commit_sha,
                embedding_model=self._embedder.model_name,
            )
            if indexed_commit_id is None:
                latest = self._store.get_latest_ready_commit(repo_id=repo_uuid)
                if latest is not None and latest[1] == commit_sha:
                    indexed_commit_id, resolved_sha = latest
        else:
            latest = self._store.get_latest_ready_commit(
                repo_id=repo_uuid,
                embedding_model=self._embedder.model_name,
            )
            if latest is None:
                latest = self._store.get_latest_ready_commit(repo_id=repo_uuid)
            if latest is not None:
                indexed_commit_id, resolved_sha = latest

        if indexed_commit_id is None or resolved_sha is None:
            raise RAGServiceError(
                f"Repository '{repo_id}' has no indexed commits yet. Run indexing first."
            )

        all_chunks: list[StoredChunk] = self._store.list_chunks(indexed_commit_id=indexed_commit_id)
        if not all_chunks:
            msg = (
                "Is repository mein koi eligible Python files/code chunks indexed nahi hain, "
                "isliye question ka answer dene ke liye sufficient evidence nahi mila."
                if resolved_lang == "hinglish"
                else (
                    "Insufficient evidence: no indexed Python code chunks were found in this "
                    "repository."
                )
            )
            return RAGAnswerResult(
                repo_id=repo_id,
                commit_sha=resolved_sha,
                answer=msg,
                insufficient_evidence=True,
                language=resolved_lang,
                metrics=RAGPerformanceMetrics(
                    total_response_ms=round((time.perf_counter() - overall_start) * 1000.0, 2),
                    memory_mb=get_process_memory_mb(),
                ),
            )

        caching_embedder = _CachingQueryEmbedder(
            self._embedder,
            cache=self._query_cache,
            lock=self._cache_lock,
            max_entries=self._max_cache_entries,
        )

        effective_mode = mode
        if mode in {"vector", "hybrid"}:
            stored_dim = len(all_chunks[0].embedding)
            if stored_dim != self._embedder.dimension:
                # Fall back to keyword retrieval safely if stored vector dimension differs.
                effective_mode = "keyword"

        retrieval_start = time.perf_counter()
        retrieval = retrieve_for_query(
            question,
            indexed_commit_id=indexed_commit_id,
            store=self._store,
            embedder=caching_embedder,
            llm=self._llm if use_rerank else None,
            config=RetrievalConfig(
                mode=effective_mode,
                use_llm_rerank=use_rerank,
                top_k_files=10,
            ),
        )
        retrieval_ms = round((time.perf_counter() - retrieval_start) * 1000.0, 2)

        with self._cache_lock:
            self._total_queries += caching_embedder.cache_requests
            self._total_cache_hits += caching_embedder.cache_hits
            hit_rate = (
                round(self._total_cache_hits / self._total_queries, 4)
                if self._total_queries > 0
                else 0.0
            )

        budget = max_context_tokens or self._settings.rag_max_context_tokens
        ctx = build_rag_context(
            retrieval.chunks,
            all_commit_chunks=all_chunks,
            max_context_tokens=budget,
            max_primary_chunks=self._settings.rag_top_k_chunks,
            include_surrounding=True,
        )

        if not ctx.selected_chunks:
            msg = (
                "Retrieved code mein is sawaal ka answer dene ke liye sufficient evidence "
                "nahi mila."
                if resolved_lang == "hinglish"
                else "Insufficient evidence: no relevant code snippets matched your query."
            )
            return RAGAnswerResult(
                repo_id=repo_id,
                commit_sha=resolved_sha,
                answer=msg,
                insufficient_evidence=True,
                language=resolved_lang,
                metrics=RAGPerformanceMetrics(
                    retrieval_latency_ms=retrieval_ms,
                    embed_query_ms=round(caching_embedder.embed_ms, 2),
                    total_response_ms=round((time.perf_counter() - overall_start) * 1000.0, 2),
                    prompt_tokens=retrieval.usage.prompt_tokens,
                    total_tokens=retrieval.usage.prompt_tokens,
                    cost_usd=retrieval.usage.cost_usd,
                    memory_mb=get_process_memory_mb(),
                    cache_hit_rate=hit_rate,
                ),
            )

        messages = build_rag_qa_messages(
            question=question,
            context_text=ctx.context_text,
            language=resolved_lang,
            history=history,
        )

        llm_start = time.perf_counter()
        llm_response = self._llm.complete(messages, temperature=0.0, max_tokens=1024)
        llm_ms = round((time.perf_counter() - llm_start) * 1000.0, 2)

        parsed = extract_json_object(llm_response.content)
        raw_answer = ""
        insufficient = False
        raw_citations: list[object] = []

        if parsed is not None:
            raw_answer = str(parsed.get("answer", "")).strip()
            insufficient = bool(parsed.get("insufficient_evidence", False))
            cites = parsed.get("citations")
            if isinstance(cites, list):
                raw_citations = cites
        else:
            raw_answer = llm_response.content.strip()

        validation = validate_citations(raw_citations, commit_chunks=all_chunks)
        valid_citations = validation.valid_citations

        if not raw_answer:
            insufficient = True
            raw_answer = (
                "Model se valid explanation generate nahi hui; insufficient evidence."
                if resolved_lang == "hinglish"
                else "Insufficient evidence: the model did not return a grounded explanation."
            )

        prompt_tokens = retrieval.usage.prompt_tokens + llm_response.usage.prompt_tokens
        completion_tokens = retrieval.usage.completion_tokens + llm_response.usage.completion_tokens
        total_cost = round(retrieval.usage.cost_usd + llm_response.usage.cost_usd, 8)
        gpu_mem = float(getattr(self._llm, "last_gpu_memory_mb", 0.0) or 0.0)

        return RAGAnswerResult(
            repo_id=repo_id,
            commit_sha=resolved_sha,
            answer=raw_answer,
            insufficient_evidence=insufficient,
            language=resolved_lang,
            citations=valid_citations,
            rejected_citations_count=validation.rejected_count,
            retrieved_context_count=len(ctx.selected_chunks),
            metrics=RAGPerformanceMetrics(
                retrieval_latency_ms=retrieval_ms,
                embed_query_ms=round(caching_embedder.embed_ms, 2),
                llm_latency_ms=llm_ms,
                total_response_ms=round((time.perf_counter() - overall_start) * 1000.0, 2),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                cost_usd=total_cost,
                memory_mb=get_process_memory_mb(),
                gpu_memory_mb=gpu_mem,
                cache_hit_rate=hit_rate,
                context_tokens_used=ctx.tokens_used,
                context_chunks_used=len(ctx.selected_chunks),
                context_chunks_dropped=ctx.chunks_dropped,
            ),
        )
