"""Reusable UI rendering helpers shared across RepoPilot Streamlit views."""

from __future__ import annotations

import contextlib
import html
import re
from typing import Any

import streamlit as st

from repopilot.ingestion.git_client import GitError, parse_repo_url
from repopilot.retrieval.github_issue import IssueFetchError, parse_issue_url
from repopilot.ui.client import (
    ApiClientError,
    check_api_health,
    check_api_readiness,
    explore_repository_api,
    get_repository_status_api,
    index_repository_api,
    list_repository_files_api,
)
from repopilot.ui.state import clear_workspace_context, record_recent_repository
from repopilot.ui.theme import status_badge_html

_CODE_FENCE_RE = re.compile(r"```([A-Za-z0-9_+-]*)\n([\s\S]*?)```", re.MULTILINE)


def validate_repo_input(raw_url: str) -> str | None:
    """Validate public GitHub repository URL before submitting backend requests."""
    cleaned = raw_url.strip()
    if not cleaned:
        return "Enter a public GitHub repository URL (e.g. https://github.com/owner/repo)."
    try:
        info = parse_repo_url(cleaned)
        if info.is_local:
            return None
        return None
    except GitError as exc:
        return str(exc)


def validate_issue_input(raw_url: str) -> str | None:
    """Validate GitHub issue URL and surface clear guidance when a repo URL is pasted."""
    cleaned = raw_url.strip()
    if not cleaned:
        return "Enter a GitHub issue URL (e.g. https://github.com/owner/repo/issues/123)."
    try:
        parse_issue_url(cleaned)
        return None
    except IssueFetchError as exc:
        try:
            parse_repo_url(cleaned)
            return (
                "That looks like a repository URL, not a GitHub issue URL. "
                "Use Dashboard / Repository Explorer / Ask RepoPilot for repositories, "
                "or paste a full issue URL like https://github.com/owner/repo/issues/123."
            )
        except GitError:
            return str(exc)


def refresh_api_connection_status() -> None:
    """Probe `/health` and `/health/ready` without fabricating always-online status."""
    api_url = str(st.session_state["api_base_url"])
    try:
        health = check_api_health(api_url)
        st.session_state["api_health"] = {"reachable": True, "detail": health}
    except ApiClientError as exc:
        st.session_state["api_health"] = {"reachable": False, "error": str(exc)}
        st.session_state["api_readiness"] = None
        return

    try:
        code, ready = check_api_readiness(api_url)
        st.session_state["api_readiness"] = {"status_code": code, "detail": ready}
    except ApiClientError as exc:
        st.session_state["api_readiness"] = {"status_code": 0, "error": str(exc)}


def analyze_and_store_repository(repo_url: str, commit_sha: str | None = None) -> bool:
    """Run `/repos/explore` and scope workspace state to the analyzed repo & commit."""
    cleaned_url = repo_url.strip()
    cleaned_sha = (commit_sha or "").strip() or None
    prev_url = str(st.session_state.get("active_repo_url", ""))
    prev_sha = str(st.session_state.get("active_commit_sha", ""))

    if cleaned_url != prev_url or (cleaned_sha or "") != prev_sha:
        clear_workspace_context()

    overview = explore_repository_api(
        str(st.session_state["api_base_url"]),
        cleaned_url,
        commit_sha=cleaned_sha,
        api_key=str(st.session_state.get("api_key", "")) or None,
    )
    st.session_state["repo_overview"] = overview
    st.session_state["active_repo_url"] = cleaned_url
    st.session_state["active_commit_sha"] = str(overview.get("commit_sha") or cleaned_sha or "")
    record_recent_repository(
        cleaned_url,
        owner=str(overview.get("owner", "")),
        repo=str(overview.get("repo", "")),
    )
    return True


def trigger_repository_index(*, force_reindex: bool = False) -> bool:
    """Enqueue `/repositories/index` for the active repository."""
    repo_url = str(
        st.session_state.get("active_repo_url") or st.session_state.get("repo_url_input") or ""
    )
    err = validate_repo_input(repo_url)
    if err:
        st.error(err)
        return False

    sha = str(st.session_state.get("active_commit_sha") or "").strip() or None
    queued = index_repository_api(
        str(st.session_state["api_base_url"]),
        repo_url,
        commit_sha=sha,
        force_reindex=force_reindex,
        api_key=str(st.session_state.get("api_key", "")) or None,
    )
    st.session_state["rag_repo_id"] = str(queued.get("repo_id", ""))
    st.session_state["rag_status"] = queued
    return True


def sync_rag_status_and_files() -> None:
    """Refresh `/repositories/{id}/status` and `/files` if ready."""
    repo_id = str(st.session_state.get("rag_repo_id", "")).strip()
    if not repo_id:
        return
    api_url = str(st.session_state["api_base_url"])
    api_key = str(st.session_state.get("api_key", "")) or None
    status_rec = get_repository_status_api(api_url, repo_id, api_key=api_key)
    st.session_state["rag_status"] = status_rec
    if status_rec.get("status") == "ready":
        with contextlib.suppress(ApiClientError):
            st.session_state["rag_files"] = list_repository_files_api(
                api_url,
                repo_id,
                api_key=api_key,
            )


def render_markdown_with_code_blocks(text: str) -> None:
    """Render Markdown prose alongside native `st.code` blocks (with copy button)."""
    pos = 0
    for match in _CODE_FENCE_RE.finditer(text):
        before = text[pos : match.start()].strip()
        if before:
            st.markdown(before)
        lang = match.group(1).strip() or "python"
        code_body = match.group(2).rstrip()
        st.code(code_body, language=lang)
        pos = match.end()
    tail = text[pos:].strip()
    if tail:
        st.markdown(tail)


def render_run_detail_panel(detail: dict[str, Any]) -> None:
    """Render agent run outcome, citations, diff, sandbox test output, and telemetry."""
    status = str(detail.get("status", "unknown"))
    tests_passed = bool(detail.get("tests_passed", False))
    sandbox_executed = bool(detail.get("sandbox_executed", False))
    test_output = str(detail.get("test_output") or "")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Run status", status)
    c2.metric("Retries", int(detail.get("retry_count", 0)))
    total_tokens = int(detail.get("total_prompt_tokens", 0)) + int(
        detail.get("total_completion_tokens", 0)
    )
    c3.metric("Tokens", total_tokens)
    c4.metric("Est. cost", f"${float(detail.get('total_cost_usd', 0.0)):.4f}")

    duration_ms = float(detail.get("total_duration_ms", 0.0))
    if duration_ms > 0:
        st.caption(f"Run ID: `{detail.get('run_id', '')}` · Total duration: `{duration_ms:.1f} ms`")

    if detail.get("error"):
        st.error(f"Run error: {detail['error']}")

    with st.container(border=True, key=f"run_candidates_{detail.get('run_id', 'active')}"):
        st.subheader("Candidate source files")
        candidates = detail.get("candidate_files") or []
        if candidates:
            st.dataframe(candidates, use_container_width=True)
        else:
            st.info("No candidate files were recorded for this run.")

    with st.container(border=True, key=f"run_rootcause_{detail.get('run_id', 'active')}"):
        st.subheader("Root cause & citations")
        explanation = str(detail.get("root_cause_explanation") or "").strip()
        if explanation:
            render_markdown_with_code_blocks(explanation)
        else:
            st.info("No root cause explanation was returned.")

        citations = detail.get("citations") or []
        if citations:
            for cite in citations:
                st.markdown(
                    f'<span class="rp-citation">{html.escape(str(cite.get("file_path", "")))}:'
                    f"L{int(cite.get('start_line', 0))}-L{int(cite.get('end_line', 0))}</span> "
                    f"{html.escape(str(cite.get('reason', '')))}",
                    unsafe_allow_html=True,
                )

    with st.container(border=True, key=f"run_diff_{detail.get('run_id', 'active')}"):
        st.subheader("Proposed patch (unified diff)")
        diff_text = str(detail.get("proposed_diff") or "").strip()
        if diff_text:
            st.code(diff_text, language="diff")
        else:
            st.info("No unified diff was proposed.")

    with st.container(border=True, key=f"run_sandbox_{detail.get('run_id', 'active')}"):
        st.subheader("Isolated sandbox verification")
        lower_out = test_output.lower()
        if sandbox_executed and tests_passed:
            badge_html = status_badge_html("Passed in Docker sandbox", tone="ok")
        elif sandbox_executed and ("no tests ran" in lower_out or "exit code 5" in lower_out):
            badge_html = status_badge_html("Skipped / No tests executed", tone="warn")
        elif sandbox_executed:
            badge_html = status_badge_html("Tests failed in Docker sandbox", tone="err")
        else:
            badge_html = status_badge_html("Sandbox not executed", tone="warn")
        st.markdown(badge_html, unsafe_allow_html=True)

        if test_output:
            st.code(test_output, language="text")

    review_feedback = str(detail.get("review_feedback") or "").strip()
    if review_feedback:
        st.subheader("Review summary")
        st.write(review_feedback)

    steps = detail.get("steps") or []
    if steps:
        with st.expander("Agent execution timeline & step telemetry"):
            st.dataframe(steps, use_container_width=True)
