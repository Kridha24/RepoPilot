"""Persistence store for agent runs and step logs (Postgres and in-memory)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Literal, Protocol

from pydantic import BaseModel, Field
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session, selectinload

from repopilot.db.models import AgentRun, AgentStep


class CitationRecord(BaseModel):
    """File and line citation explaining root cause."""

    file_path: str
    start_line: int
    end_line: int
    reason: str = ""


class RunDetailRecord(BaseModel):
    """Persisted run status, citations, diff, sandbox test output, and step logs."""

    run_id: str
    status: Literal["queued", "running", "succeeded", "failed", "budget_exceeded"]
    issue_url: str
    issue_title: str = ""
    commit_sha: str = ""
    candidate_files: list[dict[str, object]] = Field(default_factory=list)
    root_cause_explanation: str = ""
    citations: list[CitationRecord] = Field(default_factory=list)
    proposed_diff: str = ""
    modified_files: list[str] = Field(default_factory=list)
    sandbox_executed: bool = False
    tests_passed: bool = False
    test_output: str = ""
    review_feedback: str = ""
    retry_count: int = 0
    budget_exceeded: bool = False
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_cost_usd: float = 0.0
    total_duration_ms: float = 0.0
    steps: list[dict[str, object]] = Field(default_factory=list)
    error: str | None = None


class RunStore(Protocol):
    """Protocol for persisting and retrieving agent run records."""

    def create_run(self, detail: RunDetailRecord) -> None:
        """Insert a newly queued run record."""
        ...

    def save_run(self, detail: RunDetailRecord) -> None:
        """Update run fields and persist any missing step rows."""
        ...

    def get_run(self, run_id: str) -> RunDetailRecord | None:
        """Fetch a run by ID, or None if not found."""
        ...

    def list_runs(self, *, limit: int = 20) -> list[RunDetailRecord]:
        """List recent runs ordered newest first."""
        ...


class InMemoryRunStore:
    """Thread-safe-enough in-memory `RunStore` for unit tests and dry runs."""

    def __init__(self) -> None:
        self._runs: dict[str, RunDetailRecord] = {}
        self._order: list[str] = []

    def create_run(self, detail: RunDetailRecord) -> None:
        self._runs[detail.run_id] = detail.model_copy(deep=True)
        self._order.append(detail.run_id)

    def save_run(self, detail: RunDetailRecord) -> None:
        if detail.run_id not in self._runs:
            self._order.append(detail.run_id)
        self._runs[detail.run_id] = detail.model_copy(deep=True)

    def get_run(self, run_id: str) -> RunDetailRecord | None:
        rec = self._runs.get(run_id)
        return rec.model_copy(deep=True) if rec is not None else None

    def list_runs(self, *, limit: int = 20) -> list[RunDetailRecord]:
        ids = reversed(self._order[-limit:])
        return [self._runs[rid].model_copy(deep=True) for rid in ids if rid in self._runs]


def _orm_to_schema(row: AgentRun) -> RunDetailRecord:
    return RunDetailRecord(
        run_id=str(row.id),
        status=row.status,  # type: ignore[arg-type]
        issue_url=row.issue_url,
        issue_title=row.issue_title,
        commit_sha=row.commit_sha,
        candidate_files=list(row.candidate_files or []),
        root_cause_explanation=row.root_cause_explanation,
        citations=[CitationRecord(**c) for c in (row.citations or [])],  # type: ignore[arg-type]
        proposed_diff=row.proposed_diff,
        modified_files=list(row.modified_files or []),
        sandbox_executed=row.sandbox_executed,
        tests_passed=row.tests_passed,
        test_output=row.test_output,
        review_feedback=row.review_feedback,
        retry_count=row.retry_count,
        budget_exceeded=row.budget_exceeded,
        total_prompt_tokens=row.total_prompt_tokens,
        total_completion_tokens=row.total_completion_tokens,
        total_cost_usd=row.total_cost_usd,
        total_duration_ms=row.total_duration_ms,
        steps=[
            {
                "step_index": s.step_index,
                "node_name": s.node_name,
                "duration_ms": s.duration_ms,
                "prompt_tokens": s.prompt_tokens,
                "completion_tokens": s.completion_tokens,
                "cost_usd": s.cost_usd,
                "input_summary": dict(s.input_summary or {}),
                "output_summary": dict(s.output_summary or {}),
            }
            for s in row.steps
        ],
        error=row.error,
    )


class PostgresRunStore:
    """PostgreSQL-backed `RunStore` persisting runs and steps across restarts."""

    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def create_run(self, detail: RunDetailRecord) -> None:
        with Session(self._engine) as session:
            row = AgentRun(
                id=uuid.UUID(detail.run_id),
                status=detail.status,
                issue_url=detail.issue_url,
                issue_title=detail.issue_title,
                commit_sha=detail.commit_sha,
            )
            session.add(row)
            session.commit()

    def save_run(self, detail: RunDetailRecord) -> None:
        run_uuid = uuid.UUID(detail.run_id)
        with Session(self._engine) as session:
            row = session.scalar(
                select(AgentRun)
                .options(selectinload(AgentRun.steps))
                .where(AgentRun.id == run_uuid)
            )
            if row is None:
                row = AgentRun(id=run_uuid, issue_url=detail.issue_url)
                session.add(row)

            row.status = detail.status
            row.issue_title = detail.issue_title
            row.commit_sha = detail.commit_sha
            row.retry_count = detail.retry_count
            row.budget_exceeded = detail.budget_exceeded
            row.sandbox_executed = detail.sandbox_executed
            row.tests_passed = detail.tests_passed
            row.total_prompt_tokens = detail.total_prompt_tokens
            row.total_completion_tokens = detail.total_completion_tokens
            row.total_cost_usd = detail.total_cost_usd
            row.total_duration_ms = detail.total_duration_ms
            row.candidate_files = list(detail.candidate_files)
            row.root_cause_explanation = detail.root_cause_explanation
            row.citations = [c.model_dump() for c in detail.citations]
            row.proposed_diff = detail.proposed_diff
            row.modified_files = list(detail.modified_files)
            row.test_output = detail.test_output
            row.review_feedback = detail.review_feedback
            row.error = detail.error
            if detail.status in {"succeeded", "failed", "budget_exceeded"}:
                row.finished_at = datetime.now(UTC)

            existing_indices = {s.step_index for s in row.steps}
            for step in detail.steps:
                idx = int(step.get("step_index", 0))  # type: ignore[arg-type]
                if idx and idx not in existing_indices:
                    row.steps.append(
                        AgentStep(
                            run_id=run_uuid,
                            step_index=idx,
                            node_name=str(step.get("node_name", "")),
                            duration_ms=float(step.get("duration_ms", 0.0)),  # type: ignore[arg-type]
                            prompt_tokens=int(step.get("prompt_tokens", 0)),  # type: ignore[arg-type]
                            completion_tokens=int(step.get("completion_tokens", 0)),  # type: ignore[arg-type]
                            cost_usd=float(step.get("cost_usd", 0.0)),  # type: ignore[arg-type]
                            input_summary=dict(step.get("input_summary") or {}),  # type: ignore[arg-type]
                            output_summary=dict(step.get("output_summary") or {}),  # type: ignore[arg-type]
                        )
                    )
            session.commit()

    def get_run(self, run_id: str) -> RunDetailRecord | None:
        try:
            run_uuid = uuid.UUID(run_id)
        except ValueError:
            return None
        with Session(self._engine) as session:
            row = session.scalar(
                select(AgentRun)
                .options(selectinload(AgentRun.steps))
                .where(AgentRun.id == run_uuid)
            )
            return _orm_to_schema(row) if row is not None else None

    def list_runs(self, *, limit: int = 20) -> list[RunDetailRecord]:
        with Session(self._engine) as session:
            rows = session.scalars(
                select(AgentRun)
                .options(selectinload(AgentRun.steps))
                .order_by(AgentRun.created_at.desc())
                .limit(limit)
            ).all()
            return [_orm_to_schema(row) for row in rows]
