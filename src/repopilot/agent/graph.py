"""LangGraph StateGraph wiring and agent execution entrypoint."""

from __future__ import annotations

import shutil
import tempfile
import time
import uuid
from collections.abc import Callable
from pathlib import Path

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from repopilot.agent.nodes import (
    AgentDependencies,
    make_plan_node,
    make_read_file_node,
    make_review_node,
    make_run_tests_node,
    make_search_node,
    make_understand_node,
    make_write_patch_node,
)
from repopilot.agent.state import AgentRunResult, AgentState, Citation
from repopilot.agent.telemetry import RunTracker, StepLog
from repopilot.config import Settings, get_settings
from repopilot.db.repository import ChunkStore
from repopilot.ingestion.git_client import clone_and_checkout, parse_repo_url
from repopilot.ingestion.pipeline import ingest_repository
from repopilot.providers.base import EmbeddingProvider, LLMProvider, TokenUsage
from repopilot.retrieval.service import RetrievalConfig
from repopilot.sandbox.docker_runner import SandboxRunner


def _route_after_review(state: AgentState) -> str:
    if state.get("status") == "running":
        return "plan"
    return END


def _route_if_budget_exceeded(next_node: str):
    def _router(state: AgentState) -> str:
        if state.get("budget_exceeded") or state.get("status") == "budget_exceeded":
            return END
        return next_node

    return _router


def build_agent_graph(
    deps: AgentDependencies,
    *,
    checkpointer: BaseCheckpointSaver | None = None,
):
    """Compile the 7-node RepoPilot LangGraph state machine."""
    graph = StateGraph(AgentState)

    graph.add_node("understand_issue", make_understand_node(deps))
    graph.add_node("search", make_search_node(deps))
    graph.add_node("read_file", make_read_file_node(deps))
    graph.add_node("plan", make_plan_node(deps))
    graph.add_node("write_patch", make_write_patch_node(deps))
    graph.add_node("run_tests", make_run_tests_node(deps))
    graph.add_node("review", make_review_node(deps))

    graph.add_edge(START, "understand_issue")
    graph.add_conditional_edges(
        "understand_issue",
        _route_if_budget_exceeded("search"),
        {"search": "search", END: END},
    )
    graph.add_edge("search", "read_file")
    graph.add_conditional_edges(
        "read_file",
        _route_if_budget_exceeded("plan"),
        {"plan": "plan", END: END},
    )
    graph.add_conditional_edges(
        "plan",
        _route_if_budget_exceeded("write_patch"),
        {"write_patch": "write_patch", END: END},
    )
    graph.add_edge("write_patch", "run_tests")
    graph.add_edge("run_tests", "review")
    graph.add_conditional_edges(
        "review",
        _route_after_review,
        {"plan": "plan", END: END},
    )

    return graph.compile(checkpointer=checkpointer or MemorySaver())


def run_agent_for_issue(
    *,
    repo_url: str,
    issue_url: str,
    issue_title: str,
    issue_body: str,
    store: ChunkStore,
    embedder: EmbeddingProvider,
    llm: LLMProvider,
    sandbox: SandboxRunner,
    commit_sha: str | None = None,
    settings: Settings | None = None,
    retrieval_config: RetrievalConfig | None = None,
    max_retries: int = 3,
    on_step: Callable[[StepLog], None] | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    thread_id: str | None = None,
) -> AgentRunResult:
    """Ingest/checkout a repo commit and execute the full LangGraph issue-resolution loop."""
    cfg = settings or get_settings()
    bounded_retries = max(0, min(max_retries, 3))

    repo_info = parse_repo_url(repo_url)
    repo_id = store.get_or_create_repository(
        owner=repo_info.owner,
        name=repo_info.name,
        url=repo_info.clone_url,
    )

    tmp_root = Path(tempfile.mkdtemp(prefix="repopilot_agent_"))
    repo_dir = tmp_root / "source_repo"
    work_dir = tmp_root / "attempts"
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        tracker = RunTracker(max_cost_usd=cfg.max_run_cost_usd, on_step=on_step)
        resolved_sha = clone_and_checkout(repo_info, repo_dir, commit_sha=commit_sha)
        indexed_commit_id = store.get_indexed_commit_id(
            repo_id=repo_id,
            commit_sha=resolved_sha,
            embedding_model=embedder.model_name,
        )
        if indexed_commit_id is None:
            ingest_started = time.perf_counter()
            ingest_res = ingest_repository(
                repo_url,
                store=store,
                embedder=embedder,
                commit_sha=resolved_sha,
                settings=cfg,
                repo_identity=repo_info,
                local_repo_dir=repo_dir,
            )
            tracker.record_step(
                node_name="ingest",
                duration_ms=(time.perf_counter() - ingest_started) * 1000.0,
                model_name=embedder.model_name,
                usage=TokenUsage(
                    prompt_tokens=ingest_res.embedding_tokens,
                    cost_usd=ingest_res.embedding_cost_usd,
                ),
                input_summary={"commit_sha": resolved_sha[:12]},
                output_summary={
                    "chunks_created": ingest_res.chunks_created,
                    "chunks_reused": ingest_res.chunks_reused,
                },
            )
            indexed_commit_id = ingest_res.indexed_commit_id or store.get_indexed_commit_id(
                repo_id=repo_id,
                commit_sha=resolved_sha,
                embedding_model=embedder.model_name,
            )
            if indexed_commit_id is None:
                raise RuntimeError("Failed to index repository for agent execution.")

        if tracker.budget_exceeded:
            return AgentRunResult(
                status="budget_exceeded",
                issue_url=issue_url,
                commit_sha=resolved_sha,
                candidate_files=[],
                root_cause_explanation="",
                citations=[],
                proposed_diff="",
                modified_files=[],
                sandbox_executed=False,
                tests_passed=False,
                test_output="",
                review_feedback="Run spend limit reached during repository ingestion.",
                retry_count=0,
                budget_exceeded=True,
                total_prompt_tokens=tracker.total_prompt_tokens,
                total_completion_tokens=tracker.total_completion_tokens,
                total_cost_usd=tracker.total_cost_usd,
                total_duration_ms=tracker.total_duration_ms,
                steps=[s.to_dict() for s in tracker.steps],
            )

        deps = AgentDependencies(
            llm=llm,
            embedder=embedder,
            store=store,
            sandbox=sandbox,
            tracker=tracker,
            retrieval_config=retrieval_config or RetrievalConfig(mode="hybrid", top_k_files=10),
            max_file_bytes=cfg.max_file_bytes,
        )
        compiled = build_agent_graph(deps, checkpointer=checkpointer)

        initial_state: AgentState = {
            "repo_url": repo_url,
            "commit_sha": resolved_sha,
            "issue_url": issue_url,
            "issue_title": issue_title,
            "issue_body": issue_body,
            "indexed_commit_id": str(indexed_commit_id),
            "repo_dir": str(repo_dir),
            "work_dir": str(work_dir),
            "retry_count": 0,
            "max_retries": bounded_retries,
            "status": "running",
            "budget_exceeded": False,
        }
        run_config = {"configurable": {"thread_id": thread_id or str(uuid.uuid4())}}
        final_state = compiled.invoke(initial_state, run_config)

        citations = [
            Citation(
                file_path=str(c["file_path"]),
                start_line=int(c.get("start_line") or 1),
                end_line=int(c.get("end_line") or 1),
                reason=str(c.get("reason") or ""),
            )
            for c in (final_state.get("citations") or [])
        ]

        return AgentRunResult(
            status=final_state.get("status", "failed"),
            issue_url=issue_url,
            commit_sha=resolved_sha,
            candidate_files=list(final_state.get("candidate_files") or []),
            root_cause_explanation=str(final_state.get("root_cause_explanation") or ""),
            citations=citations,
            proposed_diff=str(final_state.get("proposed_diff") or ""),
            modified_files=list(final_state.get("modified_files") or []),
            sandbox_executed=bool(final_state.get("sandbox_executed", False)),
            tests_passed=bool(final_state.get("tests_passed", False)),
            test_output=str(final_state.get("test_output") or ""),
            review_feedback=str(final_state.get("review_feedback") or ""),
            retry_count=int(final_state.get("retry_count", 0)),
            budget_exceeded=bool(final_state.get("budget_exceeded", False)),
            total_prompt_tokens=int(final_state.get("total_prompt_tokens", 0)),
            total_completion_tokens=int(final_state.get("total_completion_tokens", 0)),
            total_cost_usd=float(final_state.get("total_cost_usd", 0.0)),
            total_duration_ms=float(final_state.get("total_duration_ms", 0.0)),
            steps=list(final_state.get("steps") or []),
        )
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
