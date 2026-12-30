"""FastAPI router endpoints with auth, rate limiting, and health probes."""

from __future__ import annotations

import asyncio
from dataclasses import asdict

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.responses import StreamingResponse
from sqlalchemy import text

from repopilot.api.rag_manager import (
    RepositoryConflictError,
    RepositoryNotFoundError,
    RepositoryRAGManager,
)
from repopilot.api.schemas import (
    CreateRunRequest,
    DeleteRepositoryResponse,
    ExploreRepoRequest,
    HealthResponse,
    IndexedFileContentResponse,
    IndexRepositoryRequest,
    ModuleSummarySchema,
    OpenIssueSchema,
    RagConversationRecord,
    ReadinessResponse,
    RepoExploreResponse,
    RepositoryChatRequest,
    RepositoryChatResponse,
    RepositoryFilesResponse,
    RepositoryStatusRecord,
    RunCreatedResponse,
    RunDetailResponse,
)
from repopilot.api.security import enforce_rate_limit, require_api_auth
from repopilot.api.service import RunManager
from repopilot.explorer.analyzer import analyze_repository
from repopilot.explorer.issues import fetch_open_issues
from repopilot.providers.base import ProviderError
from repopilot.rag.service import RAGServiceError
from repopilot.retrieval.github_issue import IssueFetchError
from repopilot.sandbox.docker_runner import check_docker_worker_ready

router = APIRouter()


def _get_manager(request: Request) -> RunManager:
    return request.app.state.run_manager


def _get_rag_manager(request: Request) -> RepositoryRAGManager:
    return request.app.state.rag_manager


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Liveness probe."""
    return HealthResponse(status="ok")


@router.get("/health/ready", response_model=ReadinessResponse)
def readiness_check(request: Request, response: Response) -> ReadinessResponse:
    """Readiness probe inspecting database, job queue capacity, and Docker worker."""
    manager = _get_manager(request)
    settings = request.app.state.settings
    docker_ok, docker_detail = check_docker_worker_ready()
    checks: dict[str, str] = {
        "queue": f"ok ({manager.queue_depth}/{manager.max_queue_size})",
        "docker": docker_detail,
    }

    db_engine = getattr(request.app.state, "db_engine", None)
    db_ok = True
    if db_engine is None:
        checks["database"] = "in_memory"
    else:
        try:
            with db_engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            checks["database"] = "ok"
        except Exception:
            checks["database"] = "unreachable"
            db_ok = False

    sandbox_required = settings.llm_provider != "fake"
    if not db_ok or (sandbox_required and not docker_ok):
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return ReadinessResponse(status="degraded", checks=checks)

    return ReadinessResponse(status="ready", checks=checks)


@router.post(
    "/runs",
    response_model=RunCreatedResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_api_auth), Depends(enforce_rate_limit)],
)
async def create_run(payload: CreateRunRequest, request: Request) -> RunCreatedResponse:
    """Enqueue a new RepoPilot issue investigation run."""
    manager = _get_manager(request)
    detail = await manager.submit_run(payload)
    return RunCreatedResponse(
        run_id=detail.run_id,
        status=detail.status,
        issue_url=detail.issue_url,
    )


@router.get(
    "/runs",
    response_model=list[RunDetailResponse],
    dependencies=[Depends(require_api_auth)],
)
def list_runs(request: Request, limit: int = 20) -> list[RunDetailResponse]:
    """List recent runs ordered newest first."""
    manager = _get_manager(request)
    bounded = max(1, min(limit, 100))
    return manager.list_runs(limit=bounded)


@router.get(
    "/runs/{run_id}",
    response_model=RunDetailResponse,
    dependencies=[Depends(require_api_auth)],
)
def get_run(run_id: str, request: Request) -> RunDetailResponse:
    """Fetch current or completed state for a run."""
    manager = _get_manager(request)
    detail = manager.get_run(run_id)
    if detail is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found.")
    return detail


@router.get(
    "/runs/{run_id}/stream",
    dependencies=[Depends(require_api_auth)],
)
async def stream_run(run_id: str, request: Request) -> StreamingResponse:
    """Stream Server-Sent Events (SSE) for step-by-step run progress."""
    manager = _get_manager(request)
    if manager.get_run(run_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found.")

    return StreamingResponse(
        manager.stream_events(run_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post(
    "/repos/explore",
    response_model=RepoExploreResponse,
    dependencies=[Depends(require_api_auth), Depends(enforce_rate_limit)],
)
async def explore_repository(
    payload: ExploreRepoRequest,
    request: Request,
) -> RepoExploreResponse:
    """Analyze a repository statically and fetch its open GitHub issues."""
    settings = request.app.state.settings
    token = settings.github_token.get_secret_value()

    def _run_explore() -> RepoExploreResponse:
        overview = analyze_repository(payload.repo_url, commit_sha=payload.commit_sha)
        open_issues: list[OpenIssueSchema] = []
        issues_error: str | None = None
        try:
            raw_issues = fetch_open_issues(
                overview.owner,
                overview.repo,
                limit=payload.issue_limit,
                github_token=token,
            )
            open_issues = [OpenIssueSchema(**asdict(i)) for i in raw_issues]
        except IssueFetchError as exc:
            issues_error = str(exc)

        return RepoExploreResponse(
            owner=overview.owner,
            repo=overview.repo,
            repo_url=overview.repo_url,
            commit_sha=overview.commit_sha,
            total_files=overview.total_files,
            language_counts=overview.language_counts,
            modules=[ModuleSummarySchema(**asdict(m)) for m in overview.modules],
            external_deps=overview.external_deps,
            mermaid_architecture=overview.mermaid_architecture,
            mermaid_flowchart=overview.mermaid_flowchart,
            open_issues=open_issues,
            issues_error=issues_error,
        )

    return await asyncio.to_thread(_run_explore)


@router.post(
    "/repositories/index",
    response_model=RepositoryStatusRecord,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_api_auth), Depends(enforce_rate_limit)],
)
async def index_repository_endpoint(
    payload: IndexRepositoryRequest,
    request: Request,
) -> RepositoryStatusRecord:
    """Enqueue full repository AST & vector indexing."""
    rag_manager = _get_rag_manager(request)
    return await rag_manager.enqueue_index(
        repo_url=payload.repo_url,
        commit_sha=payload.commit_sha,
        force_reindex=payload.force_reindex,
    )


@router.get(
    "/repositories/{repo_id}/status",
    response_model=RepositoryStatusRecord,
    dependencies=[Depends(require_api_auth)],
)
def get_repository_status_endpoint(
    repo_id: str,
    request: Request,
) -> RepositoryStatusRecord:
    """Get repository indexing status, commit metadata, and performance telemetry."""
    rag_manager = _get_rag_manager(request)
    try:
        return rag_manager.get_status(repo_id)
    except RepositoryNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get(
    "/repositories/{repo_id}/files",
    response_model=RepositoryFilesResponse,
    dependencies=[Depends(require_api_auth)],
)
def list_repository_files_endpoint(
    repo_id: str,
    request: Request,
) -> RepositoryFilesResponse:
    """List indexed Python files and AST symbols stored for the repository."""
    rag_manager = _get_rag_manager(request)
    try:
        commit_sha, files = rag_manager.list_indexed_files(repo_id)
    except RepositoryNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except RepositoryConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    total_chunks = sum(int(item["chunk_count"]) for item in files)  # type: ignore[arg-type]
    return RepositoryFilesResponse(
        repo_id=repo_id,
        commit_sha=commit_sha,
        total_files=len(files),
        total_chunks=total_chunks,
        files=files,  # type: ignore[arg-type]
    )


@router.get(
    "/repositories/{repo_id}/file",
    response_model=IndexedFileContentResponse,
    dependencies=[Depends(require_api_auth)],
)
def get_repository_file_content_endpoint(
    repo_id: str,
    path: str,
    request: Request,
) -> IndexedFileContentResponse:
    """Return stored AST source chunks for a single indexed repository file."""
    rag_manager = _get_rag_manager(request)
    try:
        commit_sha, content, start_line, end_line, chunk_count = (
            rag_manager.get_indexed_file_content(repo_id, path)
        )
    except RepositoryNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except RepositoryConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    return IndexedFileContentResponse(
        repo_id=repo_id,
        commit_sha=commit_sha,
        file_path=path.strip().lstrip("/"),
        content=content,
        start_line=start_line,
        end_line=end_line,
        chunk_count=chunk_count,
    )


@router.post(
    "/repositories/{repo_id}/chat",
    response_model=RepositoryChatResponse,
    dependencies=[Depends(require_api_auth), Depends(enforce_rate_limit)],
)
async def chat_repository_endpoint(
    repo_id: str,
    payload: RepositoryChatRequest,
    request: Request,
) -> RepositoryChatResponse:
    """Ask a natural-language question (English or Hinglish) about an indexed repository."""
    rag_manager = _get_rag_manager(request)
    try:
        conv_id, res = await rag_manager.chat(
            repo_id=repo_id,
            question=payload.question,
            conversation_id=payload.conversation_id,
            commit_sha=payload.commit_sha,
            mode=payload.mode,
            use_rerank=payload.use_rerank,
            max_context_tokens=payload.max_context_tokens,
            language=payload.language,
        )
    except RepositoryNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except RepositoryConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except RAGServiceError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ProviderError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Model provider error: {exc}",
        ) from exc

    return RepositoryChatResponse(
        conversation_id=conv_id,
        repo_id=res.repo_id,
        commit_sha=res.commit_sha,
        answer=res.answer,
        insufficient_evidence=res.insufficient_evidence,
        language=res.language,
        citations=res.citations,
        rejected_citations_count=res.rejected_citations_count,
        retrieved_context_count=res.retrieved_context_count,
        metrics=asdict(res.metrics),
    )


@router.get(
    "/repositories/{repo_id}/conversations",
    response_model=list[RagConversationRecord],
    dependencies=[Depends(require_api_auth)],
)
def list_repository_conversations_endpoint(
    repo_id: str,
    request: Request,
) -> list[RagConversationRecord]:
    """List Q&A conversations persisted for an indexed repository."""
    rag_manager = _get_rag_manager(request)
    try:
        return rag_manager.list_conversations(repo_id)
    except RepositoryNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.delete(
    "/repositories/{repo_id}",
    response_model=DeleteRepositoryResponse,
    dependencies=[Depends(require_api_auth)],
)
def delete_repository_endpoint(
    repo_id: str,
    request: Request,
) -> DeleteRepositoryResponse:
    """Delete a repository and cascade its commits, chunks, and RAG conversations."""
    rag_manager = _get_rag_manager(request)
    try:
        deleted = rag_manager.delete_repository(repo_id)
    except RepositoryNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return DeleteRepositoryResponse(deleted=deleted, repo_id=repo_id)
