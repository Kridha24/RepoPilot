"""Unified hybrid retrieval service and issue-to-files orchestration."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Literal

import httpx

from repopilot.config import Settings, get_settings
from repopilot.db.repository import ChunkSearchMatch, ChunkStore
from repopilot.ingestion.git_client import parse_repo_url
from repopilot.ingestion.pipeline import ingest_repository
from repopilot.providers.base import EmbeddingProvider, LLMProvider, TokenUsage
from repopilot.retrieval.github_issue import (
    GitHubIssue,
    fetch_default_branch_sha,
    fetch_github_issue,
)
from repopilot.retrieval.keyword_search import extract_search_terms, search_by_keywords
from repopilot.retrieval.reranker import (
    FileCandidate,
    RankedChunk,
    aggregate_files,
    reciprocal_rank_fusion,
    rerank_chunks_with_llm,
)
from repopilot.retrieval.vector_search import search_by_vector

RetrievalMode = Literal["vector", "keyword", "hybrid"]


@dataclass(frozen=True, slots=True)
class RetrievalConfig:
    """Knobs for controlling retrieval mode, fusion, and reranking."""

    mode: RetrievalMode = "hybrid"
    use_llm_rerank: bool = False
    vector_limit: int = 30
    keyword_limit: int = 30
    rrf_k: int = 60
    vector_weight: float = 1.0
    keyword_weight: float = 1.0
    top_k_files: int = 10
    llm_rerank_candidates: int = 15


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    """Ranked files, chunks, and token usage from a retrieval query."""

    files: list[FileCandidate]
    chunks: list[RankedChunk]
    query_terms: list[str] = field(default_factory=list)
    usage: TokenUsage = field(default_factory=TokenUsage)


@dataclass(frozen=True, slots=True)
class IssueRetrievalResult:
    """End-to-end result for retrieving candidate files from a GitHub issue URL."""

    issue: GitHubIssue
    commit_sha: str
    retrieval: RetrievalResult


def _hits_to_ranked(
    hits: list[ChunkSearchMatch], *, source: Literal["vector", "keyword"]
) -> list[RankedChunk]:
    if source == "vector":
        return [
            RankedChunk(chunk=hit.chunk, score=hit.score, vector_rank=idx)
            for idx, hit in enumerate(hits, start=1)
        ]
    return [
        RankedChunk(chunk=hit.chunk, score=hit.score, keyword_rank=idx)
        for idx, hit in enumerate(hits, start=1)
    ]


def retrieve_for_query(
    query_text: str,
    *,
    indexed_commit_id: uuid.UUID,
    store: ChunkStore,
    embedder: EmbeddingProvider | None = None,
    llm: LLMProvider | None = None,
    config: RetrievalConfig | None = None,
) -> RetrievalResult:
    """Run vector, keyword, or hybrid retrieval + optional LLM rerank on an indexed commit."""
    cfg = config or RetrievalConfig()
    vector_hits: list[ChunkSearchMatch] = []
    keyword_hits: list[ChunkSearchMatch] = []
    prompt_tokens = 0
    completion_tokens = 0
    cost_usd = 0.0

    if cfg.mode in {"vector", "hybrid"}:
        if embedder is None:
            raise ValueError("An EmbeddingProvider is required for vector or hybrid retrieval.")
        vector_hits, emb_usage = search_by_vector(
            store=store,
            embedder=embedder,
            indexed_commit_id=indexed_commit_id,
            query_text=query_text,
            limit=cfg.vector_limit,
        )
        prompt_tokens += emb_usage.prompt_tokens
        cost_usd += emb_usage.cost_usd

    terms: list[str] = []
    if cfg.mode in {"keyword", "hybrid"}:
        terms = extract_search_terms(query_text)
        keyword_hits = search_by_keywords(
            store=store,
            indexed_commit_id=indexed_commit_id,
            query_text=query_text,
            limit=cfg.keyword_limit,
        )

    if cfg.mode == "vector":
        ranked = _hits_to_ranked(vector_hits, source="vector")
    elif cfg.mode == "keyword":
        ranked = _hits_to_ranked(keyword_hits, source="keyword")
    else:
        ranked = reciprocal_rank_fusion(
            vector_hits,
            keyword_hits,
            k=cfg.rrf_k,
            vector_weight=cfg.vector_weight,
            keyword_weight=cfg.keyword_weight,
        )

    if cfg.use_llm_rerank and llm is not None and ranked:
        ranked, llm_usage = rerank_chunks_with_llm(
            query_text=query_text,
            candidates=ranked,
            llm=llm,
            max_candidates=cfg.llm_rerank_candidates,
        )
        prompt_tokens += llm_usage.prompt_tokens
        completion_tokens += llm_usage.completion_tokens
        cost_usd += llm_usage.cost_usd

    files = aggregate_files(ranked, top_k=cfg.top_k_files)
    return RetrievalResult(
        files=files,
        chunks=ranked,
        query_terms=terms,
        usage=TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost_usd,
        ),
    )


def retrieve_for_issue_url(
    issue_url: str,
    *,
    store: ChunkStore,
    embedder: EmbeddingProvider,
    llm: LLMProvider | None = None,
    commit_sha: str | None = None,
    repo_source: str | None = None,
    settings: Settings | None = None,
    config: RetrievalConfig | None = None,
    github_client: httpx.Client | None = None,
) -> IssueRetrievalResult:
    """Fetch a GitHub issue, ensure the repository commit is indexed, and return top files."""
    cfg_settings = settings or get_settings()
    token = cfg_settings.github_token.get_secret_value()
    issue = fetch_github_issue(issue_url, github_token=token, client=github_client)

    target_repo = repo_source or issue.repo_url
    repo_info = parse_repo_url(target_repo)
    repo_id = store.get_or_create_repository(
        owner=repo_info.owner,
        name=repo_info.name,
        url=repo_info.clone_url,
    )

    resolved_sha = commit_sha
    if resolved_sha is None and not repo_info.is_local:
        resolved_sha = fetch_default_branch_sha(
            issue.owner,
            issue.repo,
            github_token=token,
            client=github_client,
        )

    indexed_commit_id = (
        store.get_indexed_commit_id(
            repo_id=repo_id,
            commit_sha=resolved_sha,
            embedding_model=embedder.model_name,
        )
        if resolved_sha is not None
        else None
    )

    if indexed_commit_id is None:
        ingest_res = ingest_repository(
            target_repo,
            store=store,
            embedder=embedder,
            commit_sha=resolved_sha,
            settings=cfg_settings,
        )
        resolved_sha = ingest_res.commit_sha
        indexed_commit_id = ingest_res.indexed_commit_id or store.get_indexed_commit_id(
            repo_id=repo_id,
            commit_sha=resolved_sha,
            embedding_model=embedder.model_name,
        )

    if indexed_commit_id is None or resolved_sha is None:
        raise RuntimeError("Failed to obtain indexed commit snapshot for retrieval.")

    retrieval = retrieve_for_query(
        issue.query_text(),
        indexed_commit_id=indexed_commit_id,
        store=store,
        embedder=embedder,
        llm=llm,
        config=config,
    )
    return IssueRetrievalResult(
        issue=issue,
        commit_sha=resolved_sha,
        retrieval=retrieval,
    )
