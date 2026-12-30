"""Pydantic request and response schemas for the RepoPilot FastAPI service."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from repopilot.db.rag_store import (
    RagCitationRecord,
    RagConversationRecord,
    RepositoryStatusRecord,
)
from repopilot.db.run_store import CitationRecord as CitationSchema
from repopilot.db.run_store import RunDetailRecord as RunDetailResponse
from repopilot.ingestion.git_client import GitError, parse_repo_url
from repopilot.retrieval.github_issue import IssueFetchError, parse_issue_url

RunStatusLiteral = Literal["queued", "running", "succeeded", "failed", "budget_exceeded"]


class HealthResponse(BaseModel):
    """Basic liveness health check payload."""

    status: Literal["ok"] = "ok"


class ReadinessResponse(BaseModel):
    """Deep readiness check payload inspecting DB, queue, and sandbox runtime."""

    status: Literal["ready", "degraded"]
    checks: dict[str, str] = Field(default_factory=dict)


class CreateRunRequest(BaseModel):
    """Payload to start a RepoPilot investigation for a public GitHub issue."""

    issue_url: str = Field(..., min_length=1, description="Public GitHub issue URL.")
    commit_sha: str | None = Field(
        default=None,
        description="Optional commit SHA to check out instead of default branch HEAD.",
    )
    repo_source: str | None = Field(
        default=None,
        description="Optional local git repository override for offline/test runs.",
    )
    max_retries: int = Field(default=3, ge=0, le=3)

    @field_validator("issue_url")
    @classmethod
    def _validate_issue_url(cls, value: str) -> str:
        try:
            ref = parse_issue_url(value)
        except IssueFetchError as exc:
            raise ValueError(str(exc)) from exc
        return ref.url


class RunCreatedResponse(BaseModel):
    """Response returned immediately when an agent run is queued."""

    run_id: str
    status: RunStatusLiteral
    issue_url: str


class ExploreRepoRequest(BaseModel):
    """Payload to statically inspect a public GitHub repository."""

    repo_url: str = Field(
        ...,
        min_length=1,
        description="Public GitHub repository URL (e.g. https://github.com/owner/repo.git).",
    )
    commit_sha: str | None = Field(default=None)
    issue_limit: int = Field(default=20, ge=1, le=50)

    @field_validator("repo_url")
    @classmethod
    def _validate_repo_url(cls, value: str) -> str:
        try:
            parse_repo_url(value)
        except GitError as exc:
            raise ValueError(str(exc)) from exc
        return value.strip()


class ModuleSummarySchema(BaseModel):
    """AST summary of a single Python file."""

    file_path: str
    module_name: str
    line_count: int
    classes: list[str] = Field(default_factory=list)
    functions: list[str] = Field(default_factory=list)
    internal_imports: list[str] = Field(default_factory=list)
    external_imports: list[str] = Field(default_factory=list)


class OpenIssueSchema(BaseModel):
    """Open GitHub issue metadata."""

    number: int
    title: str
    url: str
    comments: int = 0
    labels: list[str] = Field(default_factory=list)
    body_preview: str = ""


class RepoExploreResponse(BaseModel):
    """Repository architecture, Mermaid diagrams, and open issues."""

    owner: str
    repo: str
    repo_url: str
    commit_sha: str
    total_files: int
    language_counts: dict[str, int] = Field(default_factory=dict)
    modules: list[ModuleSummarySchema] = Field(default_factory=list)
    external_deps: list[str] = Field(default_factory=list)
    mermaid_architecture: str
    mermaid_flowchart: str
    open_issues: list[OpenIssueSchema] = Field(default_factory=list)
    issues_error: str | None = None


class IndexRepositoryRequest(BaseModel):
    """Payload to enqueue full repository ingestion and AST/vector indexing."""

    repo_url: str = Field(..., min_length=1)
    commit_sha: str | None = Field(default=None)
    force_reindex: bool = Field(default=False)

    @field_validator("repo_url")
    @classmethod
    def _validate_repo_url(cls, value: str) -> str:
        try:
            parse_repo_url(value)
        except GitError as exc:
            raise ValueError(str(exc)) from exc
        return value.strip()


class IndexedSymbolSchema(BaseModel):
    """AST symbol span inside an indexed file."""

    symbol_name: str
    symbol_type: str
    start_line: int
    end_line: int


class IndexedFileSchema(BaseModel):
    """Indexed repository file summary with stored AST symbols."""

    file_path: str
    chunk_count: int
    total_tokens: int
    symbols: list[IndexedSymbolSchema] = Field(default_factory=list)


class RepositoryFilesResponse(BaseModel):
    """Indexed file catalog for an indexed repository."""

    repo_id: str
    commit_sha: str
    total_files: int
    total_chunks: int
    files: list[IndexedFileSchema] = Field(default_factory=list)


class IndexedFileContentResponse(BaseModel):
    """Reconstructed source code preview for an indexed repository file."""

    repo_id: str
    commit_sha: str
    file_path: str
    content: str
    start_line: int
    end_line: int
    chunk_count: int


class RepositoryChatRequest(BaseModel):
    """Question-answering payload for an indexed repository."""

    question: str = Field(..., min_length=1, max_length=2000)
    conversation_id: str | None = Field(default=None)
    commit_sha: str | None = Field(default=None)
    mode: Literal["vector", "keyword", "hybrid"] = "hybrid"
    use_rerank: bool = Field(default=False)
    max_context_tokens: int | None = Field(default=None, ge=256, le=32_768)
    language: Literal["auto", "en", "hinglish"] = "auto"


class RepositoryChatResponse(BaseModel):
    """Grounded RAG answer with validated citations and runtime metrics."""

    conversation_id: str
    repo_id: str
    commit_sha: str
    answer: str
    insufficient_evidence: bool
    language: Literal["en", "hinglish"]
    citations: list[RagCitationRecord] = Field(default_factory=list)
    rejected_citations_count: int = 0
    retrieved_context_count: int = 0
    metrics: dict[str, object] = Field(default_factory=dict)


class DeleteRepositoryResponse(BaseModel):
    """Confirmation payload after deleting an indexed repository."""

    deleted: bool
    repo_id: str


__all__ = [
    "CitationSchema",
    "CreateRunRequest",
    "DeleteRepositoryResponse",
    "ExploreRepoRequest",
    "HealthResponse",
    "IndexRepositoryRequest",
    "IndexedFileContentResponse",
    "IndexedFileSchema",
    "IndexedSymbolSchema",
    "ModuleSummarySchema",
    "OpenIssueSchema",
    "RagCitationRecord",
    "RagConversationRecord",
    "ReadinessResponse",
    "RepoExploreResponse",
    "RepositoryChatRequest",
    "RepositoryChatResponse",
    "RepositoryFilesResponse",
    "RepositoryStatusRecord",
    "RunCreatedResponse",
    "RunDetailResponse",
    "RunStatusLiteral",
]
