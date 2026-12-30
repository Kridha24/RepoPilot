"""FastAPI router endpoints with auth, rate limiting, and health probes."""

from __future__ import annotations

import asyncio
import shutil
from dataclasses import asdict

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.responses import StreamingResponse
from sqlalchemy import text

from repopilot.api.schemas import (
    CreateRunRequest,
    ExploreRepoRequest,
    HealthResponse,
    ModuleSummarySchema,
    OpenIssueSchema,
    ReadinessResponse,
    RepoExploreResponse,
    RunCreatedResponse,
    RunDetailResponse,
)
from repopilot.api.security import enforce_rate_limit, require_api_auth
from repopilot.api.service import RunManager
from repopilot.explorer.analyzer import analyze_repository
from repopilot.explorer.issues import fetch_open_issues
from repopilot.retrieval.github_issue import IssueFetchError

router = APIRouter()


def _get_manager(request: Request) -> RunManager:
    return request.app.state.run_manager


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Liveness probe."""
    return HealthResponse(status="ok")


@router.get("/health/ready", response_model=ReadinessResponse)
def readiness_check(request: Request, response: Response) -> ReadinessResponse:
    """Readiness probe inspecting database, job queue capacity, and Docker availability."""
    manager = _get_manager(request)
    checks: dict[str, str] = {
        "queue": f"ok ({manager.queue_depth}/{manager.max_queue_size})",
        "docker": "ok" if shutil.which("docker") is not None else "unavailable",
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

    if not db_ok:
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
