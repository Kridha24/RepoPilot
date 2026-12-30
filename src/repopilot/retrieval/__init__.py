"""Hybrid retrieval package: vector + keyword search, RRF, and reranking."""

from repopilot.retrieval.github_issue import (
    GitHubIssue,
    IssueFetchError,
    ParsedIssueRef,
    fetch_default_branch_sha,
    fetch_github_issue,
    parse_issue_url,
)
from repopilot.retrieval.keyword_search import extract_search_terms, search_by_keywords
from repopilot.retrieval.reranker import (
    FileCandidate,
    RankedChunk,
    aggregate_files,
    reciprocal_rank_fusion,
    rerank_chunks_with_llm,
)
from repopilot.retrieval.service import (
    IssueRetrievalResult,
    RetrievalConfig,
    RetrievalMode,
    RetrievalResult,
    retrieve_for_issue_url,
    retrieve_for_query,
)
from repopilot.retrieval.vector_search import search_by_vector

__all__ = [
    "FileCandidate",
    "GitHubIssue",
    "IssueFetchError",
    "IssueRetrievalResult",
    "ParsedIssueRef",
    "RankedChunk",
    "RetrievalConfig",
    "RetrievalMode",
    "RetrievalResult",
    "aggregate_files",
    "extract_search_terms",
    "fetch_default_branch_sha",
    "fetch_github_issue",
    "parse_issue_url",
    "reciprocal_rank_fusion",
    "rerank_chunks_with_llm",
    "retrieve_for_issue_url",
    "retrieve_for_query",
    "search_by_keywords",
    "search_by_vector",
]
