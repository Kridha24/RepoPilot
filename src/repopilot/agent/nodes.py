"""The 7 LangGraph agent nodes for issue understanding, patching, and verification."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from repopilot.agent.prompts import (
    build_plan_messages,
    build_review_messages,
    build_understand_messages,
    build_write_patch_messages,
    extract_json_object,
)
from repopilot.agent.state import AgentState
from repopilot.agent.telemetry import RunTracker
from repopilot.db.repository import ChunkStore
from repopilot.ingestion.filters import evaluate_file
from repopilot.providers.base import EmbeddingProvider, LLMProvider, TokenUsage
from repopilot.retrieval.service import RetrievalConfig, retrieve_for_query
from repopilot.sandbox.docker_runner import SandboxRunner
from repopilot.sandbox.patch_applier import (
    FileEdit,
    NewFileSpec,
    PatchApplyError,
    PatchProposal,
    apply_patch_proposal,
)


@dataclass(slots=True)
class AgentDependencies:
    """Injected services used by LangGraph node functions."""

    llm: LLMProvider
    embedder: EmbeddingProvider
    store: ChunkStore
    sandbox: SandboxRunner
    tracker: RunTracker
    retrieval_config: RetrievalConfig
    max_files_to_read: int = 5
    max_file_bytes: int = 204_800


def _telemetry_patch(tracker: RunTracker) -> dict[str, object]:
    patch: dict[str, object] = {
        "steps": [s.to_dict() for s in tracker.steps],
        "total_prompt_tokens": tracker.total_prompt_tokens,
        "total_completion_tokens": tracker.total_completion_tokens,
        "total_cost_usd": tracker.total_cost_usd,
        "total_duration_ms": tracker.total_duration_ms,
        "budget_exceeded": tracker.budget_exceeded,
    }
    if tracker.budget_exceeded:
        patch["status"] = "budget_exceeded"
    return patch


def _add_line_numbers(text: str) -> str:
    return "\n".join(f"{idx:04d}: {line}" for idx, line in enumerate(text.splitlines(), start=1))


def make_understand_node(deps: AgentDependencies):
    """Node 1: Parse issue title/body into a summary and search queries."""

    def understand_issue(state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        title = state.get("issue_title", "")
        body = state.get("issue_body", "")

        if deps.tracker.budget_exceeded:
            deps.tracker.record_step(
                node_name="understand_issue",
                duration_ms=(time.perf_counter() - started) * 1000.0,
                output_summary={"skipped": "budget_exceeded"},
            )
            return {
                "problem_summary": title,
                "search_queries": [title],
                "status": "budget_exceeded",
                **_telemetry_patch(deps.tracker),
            }

        resp = deps.llm.complete(build_understand_messages(title, body))
        parsed = extract_json_object(resp.content) or {}
        summary = str(parsed.get("summary") or title).strip()
        raw_queries = parsed.get("search_queries")
        if isinstance(raw_queries, list) and raw_queries:
            queries = [str(q).strip() for q in raw_queries if str(q).strip()][:5]
        else:
            queries = [title]

        deps.tracker.record_step(
            node_name="understand_issue",
            duration_ms=(time.perf_counter() - started) * 1000.0,
            model_name=deps.llm.model_name,
            usage=resp.usage,
            input_summary={"issue_title": title[:120]},
            output_summary={"query_count": len(queries)},
        )
        return {
            "problem_summary": summary,
            "search_queries": queries,
            **_telemetry_patch(deps.tracker),
        }

    return understand_issue


def make_search_node(deps: AgentDependencies):
    """Node 2: Hybrid vector + keyword search against the indexed pre-fix commit."""

    def search(state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        commit_id = uuid.UUID(state["indexed_commit_id"])
        issue_text = f"{state.get('issue_title', '')}\n\n{state.get('issue_body', '')}".strip()
        extra_queries = " ".join(state.get("search_queries", []))
        combined_query = f"{issue_text}\n{extra_queries}".strip()

        res = retrieve_for_query(
            combined_query,
            indexed_commit_id=commit_id,
            store=deps.store,
            embedder=deps.embedder,
            llm=None if deps.tracker.budget_exceeded else deps.llm,
            config=deps.retrieval_config,
        )
        candidates = [
            {
                "file_path": f.file_path,
                "score": round(f.score, 6),
                "best_symbol": f.best_symbol,
                "start_line": f.start_line,
                "end_line": f.end_line,
                "matched_chunks": f.matched_chunks,
            }
            for f in res.files
        ]

        deps.tracker.record_step(
            node_name="search",
            duration_ms=(time.perf_counter() - started) * 1000.0,
            model_name=deps.embedder.model_name,
            usage=res.usage,
            input_summary={"query_terms": res.query_terms[:10]},
            output_summary={"candidate_files": [c["file_path"] for c in candidates[:5]]},
        )
        return {
            "candidate_files": candidates,
            **_telemetry_patch(deps.tracker),
        }

    return search


def make_read_file_node(deps: AgentDependencies):
    """Node 3: Safely read top candidate files with 1-based line numbers."""

    def read_file(state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        repo_dir = Path(state["repo_dir"]).resolve()
        candidates = state.get("candidate_files", [])

        file_contents: dict[str, str] = {}
        for item in candidates[: deps.max_files_to_read]:
            rel_str = str(item.get("file_path", ""))
            if not rel_str:
                continue
            rel_path = Path(rel_str)
            if rel_path.is_absolute() or ".." in rel_path.parts:
                continue
            abs_path = (repo_dir / rel_path).resolve()
            if repo_dir not in abs_path.parents or not abs_path.is_file():
                continue

            decision = evaluate_file(
                rel_path,
                abs_path.read_bytes(),
                max_file_bytes=deps.max_file_bytes,
            )
            if decision.include and decision.text is not None:
                file_contents[rel_str] = _add_line_numbers(decision.text)

        deps.tracker.record_step(
            node_name="read_file",
            duration_ms=(time.perf_counter() - started) * 1000.0,
            input_summary={"requested": len(candidates[: deps.max_files_to_read])},
            output_summary={"files_read": list(file_contents.keys())},
        )
        return {
            "file_contents": file_contents,
            **_telemetry_patch(deps.tracker),
        }

    return read_file


def make_plan_node(deps: AgentDependencies):
    """Node 4: Explain root cause with file/line citations and plan the fix."""

    def plan(state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        if deps.tracker.budget_exceeded:
            deps.tracker.record_step(
                node_name="plan",
                duration_ms=(time.perf_counter() - started) * 1000.0,
                output_summary={"skipped": "budget_exceeded"},
            )
            return {"status": "budget_exceeded", **_telemetry_patch(deps.tracker)}

        feedback = state.get("review_feedback", "")
        if state.get("patch_error"):
            feedback = f"{feedback}\nPatch error: {state['patch_error']}".strip()
        elif state.get("test_output") and not state.get("tests_passed", False):
            feedback = f"{feedback}\nFailing test output:\n{state['test_output']}".strip()

        messages = build_plan_messages(
            issue_title=state.get("issue_title", ""),
            issue_body=state.get("issue_body", ""),
            problem_summary=state.get("problem_summary", ""),
            file_contents=state.get("file_contents", {}),
            previous_feedback=feedback,
        )
        resp = deps.llm.complete(messages)
        parsed = extract_json_object(resp.content) or {}

        root_cause = str(parsed.get("root_cause") or resp.content).strip()
        fix_plan = str(parsed.get("plan") or "Apply minimal fix and add unit test.").strip()

        raw_citations = parsed.get("citations")
        citations: list[dict[str, object]] = []
        if isinstance(raw_citations, list):
            for c in raw_citations:
                if isinstance(c, dict) and c.get("file_path"):
                    citations.append(
                        {
                            "file_path": str(c["file_path"]),
                            "start_line": int(c.get("start_line") or 1),
                            "end_line": int(c.get("end_line") or 1),
                            "reason": str(c.get("reason") or ""),
                        }
                    )

        deps.tracker.record_step(
            node_name="plan",
            duration_ms=(time.perf_counter() - started) * 1000.0,
            model_name=deps.llm.model_name,
            usage=resp.usage,
            input_summary={"retry_count": state.get("retry_count", 0)},
            output_summary={"citations": len(citations)},
        )
        return {
            "root_cause_explanation": root_cause,
            "citations": citations,
            "fix_plan": fix_plan,
            **_telemetry_patch(deps.tracker),
        }

    return plan


def _parse_patch_proposal(raw_content: str) -> PatchProposal:
    parsed = extract_json_object(raw_content)
    if parsed is None:
        raise PatchApplyError("LLM did not return valid JSON for patch proposal.")

    edits: list[FileEdit] = []
    for item in parsed.get("edits") or []:
        if (
            isinstance(item, dict)
            and "file_path" in item
            and "search" in item
            and "replace" in item
        ):
            edits.append(
                FileEdit(
                    file_path=str(item["file_path"]),
                    search=str(item["search"]),
                    replace=str(item["replace"]),
                )
            )

    test_files: list[NewFileSpec] = []
    for item in parsed.get("test_files") or []:
        if isinstance(item, dict) and "file_path" in item and "content" in item:
            test_files.append(
                NewFileSpec(
                    file_path=str(item["file_path"]),
                    content=str(item["content"]),
                )
            )

    test_paths = [str(p) for p in (parsed.get("test_paths") or []) if str(p).strip()]
    return PatchProposal(edits=edits, test_files=test_files, test_paths=test_paths)


def make_write_patch_node(deps: AgentDependencies):
    """Node 5: Generate code + test patch and apply it to an isolated workspace copy."""

    def write_patch(state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        if deps.tracker.budget_exceeded:
            deps.tracker.record_step(
                node_name="write_patch",
                duration_ms=(time.perf_counter() - started) * 1000.0,
                output_summary={"skipped": "budget_exceeded"},
            )
            return {"status": "budget_exceeded", **_telemetry_patch(deps.tracker)}

        previous_error = state.get("patch_error") or ""
        if not previous_error and state.get("test_output") and not state.get("tests_passed", False):
            previous_error = state["test_output"]

        messages = build_write_patch_messages(
            issue_title=state.get("issue_title", ""),
            root_cause=state.get("root_cause_explanation", ""),
            fix_plan=state.get("fix_plan", ""),
            file_contents=state.get("file_contents", {}),
            previous_error=previous_error,
        )
        resp = deps.llm.complete(messages)

        repo_dir = Path(state["repo_dir"])
        work_root = Path(state["work_dir"])
        attempt = state.get("retry_count", 0)
        workspace_copy = work_root / f"attempt_{attempt}"

        patch_error: str | None = None
        proposed_diff = ""
        modified_files: list[str] = []
        test_paths: list[str] = []

        try:
            proposal = _parse_patch_proposal(resp.content)
            applied = apply_patch_proposal(repo_dir, workspace_copy, proposal)
            proposed_diff = applied.unified_diff
            modified_files = applied.modified_files
            test_paths = applied.test_paths
        except PatchApplyError as exc:
            patch_error = str(exc)

        deps.tracker.record_step(
            node_name="write_patch",
            duration_ms=(time.perf_counter() - started) * 1000.0,
            model_name=deps.llm.model_name,
            usage=resp.usage,
            input_summary={"attempt": attempt},
            output_summary={
                "modified_files": modified_files,
                "patch_error": patch_error,
            },
        )
        return {
            "proposed_diff": proposed_diff,
            "modified_files": modified_files,
            "test_paths": test_paths,
            "workspace_copy_dir": str(workspace_copy),
            "patch_error": patch_error,
            **_telemetry_patch(deps.tracker),
        }

    return write_patch


def make_run_tests_node(deps: AgentDependencies):
    """Node 6: Execute tests strictly inside the isolated Docker sandbox."""

    def run_tests(state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        if state.get("patch_error"):
            deps.tracker.record_step(
                node_name="run_tests",
                duration_ms=(time.perf_counter() - started) * 1000.0,
                output_summary={"skipped": "patch_error"},
            )
            return {
                "sandbox_executed": False,
                "tests_passed": False,
                "test_exit_code": -1,
                "test_output": f"Patch failed before test execution: {state['patch_error']}",
                **_telemetry_patch(deps.tracker),
            }

        workspace_dir = Path(state["workspace_copy_dir"])
        test_paths = state.get("test_paths") or None
        sandbox_res = deps.sandbox.run_tests(workspace_dir, test_paths=test_paths)

        deps.tracker.record_step(
            node_name="run_tests",
            duration_ms=(time.perf_counter() - started) * 1000.0,
            usage=TokenUsage(),
            input_summary={"test_paths": test_paths or ["<default>"]},
            output_summary={
                "sandbox_executed": sandbox_res.executed,
                "passed": sandbox_res.passed,
                "exit_code": sandbox_res.exit_code,
            },
        )
        return {
            "sandbox_executed": sandbox_res.executed,
            "tests_passed": sandbox_res.passed,
            "test_exit_code": sandbox_res.exit_code,
            "test_output": sandbox_res.combined_output,
            **_telemetry_patch(deps.tracker),
        }

    return run_tests


def make_review_node(deps: AgentDependencies):
    """Node 7: Review test outcome, update retry count, and set final status."""

    def review(state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        tests_passed = bool(state.get("tests_passed", False))
        sandbox_executed = bool(state.get("sandbox_executed", False))
        patch_error = state.get("patch_error")
        retry_count = int(state.get("retry_count", 0))
        max_retries = int(state.get("max_retries", 3))

        feedback = ""
        usage = TokenUsage()
        model_name = "none"

        if not deps.tracker.budget_exceeded:
            messages = build_review_messages(
                issue_title=state.get("issue_title", ""),
                proposed_diff=state.get("proposed_diff", ""),
                tests_passed=tests_passed,
                sandbox_executed=sandbox_executed,
                test_output=state.get("test_output", ""),
            )
            resp = deps.llm.complete(messages, max_tokens=512)
            usage = resp.usage
            model_name = deps.llm.model_name
            parsed = extract_json_object(resp.content) or {}
            feedback = str(parsed.get("feedback") or parsed.get("summary") or resp.content).strip()

        if deps.tracker.budget_exceeded or state.get("status") == "budget_exceeded":
            status = "budget_exceeded"
            next_retry = retry_count
        elif tests_passed:
            status = "succeeded"
            next_retry = retry_count
        elif not sandbox_executed and not patch_error:
            # Infrastructure failure (e.g., Docker unavailable) cannot be fixed by retrying LLM.
            status = "failed"
            next_retry = retry_count
        elif retry_count < max_retries:
            status = "running"
            next_retry = retry_count + 1
        else:
            status = "failed"
            next_retry = retry_count

        deps.tracker.record_step(
            node_name="review",
            duration_ms=(time.perf_counter() - started) * 1000.0,
            model_name=model_name,
            usage=usage,
            input_summary={"tests_passed": tests_passed, "retry_count": retry_count},
            output_summary={"status": status, "next_retry_count": next_retry},
        )
        return {
            "review_feedback": feedback,
            "retry_count": next_retry,
            "status": status,
            **_telemetry_patch(deps.tracker),
        }

    return review
