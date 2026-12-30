"""LangGraph agent state and final structured result models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, TypedDict

RunStatus = Literal["running", "succeeded", "failed", "budget_exceeded"]


class AgentState(TypedDict, total=False):
    """Mutable graph state passed across RepoPilot LangGraph nodes."""

    # Inputs
    repo_url: str
    commit_sha: str
    issue_url: str
    issue_title: str
    issue_body: str

    # Workspace & index references
    indexed_commit_id: str
    repo_dir: str
    work_dir: str

    # Understand & search
    problem_summary: str
    search_queries: list[str]
    candidate_files: list[dict[str, object]]
    matched_ranges: dict[str, list[tuple[int, int]]]
    file_contents: dict[str, str]

    # Plan & patch
    root_cause_explanation: str
    citations: list[dict[str, object]]
    fix_plan: str
    proposed_diff: str
    modified_files: list[str]
    test_paths: list[str]
    baseline_copy_dir: str
    workspace_copy_dir: str
    patch_error: str | None

    # Test & review loop
    sandbox_executed: bool
    tests_passed: bool
    test_exit_code: int
    test_output: str
    review_feedback: str
    retry_count: int
    max_retries: int
    status: RunStatus
    budget_exceeded: bool

    # Telemetry snapshots
    steps: list[dict[str, object]]
    total_prompt_tokens: int
    total_completion_tokens: int
    total_cost_usd: float
    total_duration_ms: float


@dataclass(frozen=True, slots=True)
class Citation:
    """File and line-range citation explaining root cause."""

    file_path: str
    start_line: int
    end_line: int
    reason: str = ""


@dataclass(frozen=True, slots=True)
class AgentRunResult:
    """Final output returned after running the RepoPilot agent graph."""

    status: RunStatus
    issue_url: str
    commit_sha: str
    candidate_files: list[dict[str, object]]
    root_cause_explanation: str
    citations: list[Citation]
    proposed_diff: str
    modified_files: list[str]
    sandbox_executed: bool
    tests_passed: bool
    test_output: str
    review_feedback: str
    retry_count: int
    budget_exceeded: bool
    total_prompt_tokens: int
    total_completion_tokens: int
    total_cost_usd: float
    total_duration_ms: float
    steps: list[dict[str, object]] = field(default_factory=list)
