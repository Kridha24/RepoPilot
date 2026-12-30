"""Streamlit web UI for RepoPilot: Repo Explorer (diagrams + issues) and Issue Agent."""

from __future__ import annotations

import html
import os
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

from repopilot.ui.client import (
    explore_repository_api,
    fetch_run_detail,
    stream_run_events,
    submit_issue_run,
)

DEFAULT_API_URL = os.getenv("REPOPILOT_API_URL", "http://localhost:8000")
DEFAULT_API_KEY = os.getenv("API_AUTH_KEY", "")


def _render_mermaid(mermaid_code: str, *, height: int = 420) -> None:
    escaped = html.escape(mermaid_code)
    snippet = f"""
    <div style="background:#0e1117;padding:12px;border-radius:8px;overflow:auto;">
      <pre class="mermaid">{escaped}</pre>
    </div>
    <script type="module">
      import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs';
      mermaid.initialize({{ startOnLoad: true, theme: 'dark', securityLevel: 'strict' }});
    </script>
    """
    components.html(snippet, height=height, scrolling=True)


def _render_run_result(detail: dict[str, Any]) -> None:
    status = str(detail.get("status", "unknown"))
    tests_passed = bool(detail.get("tests_passed", False))
    sandbox_executed = bool(detail.get("sandbox_executed", False))

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Status", status)
    col2.metric("Retries", int(detail.get("retry_count", 0)))
    total_tokens = int(detail.get("total_prompt_tokens", 0)) + int(
        detail.get("total_completion_tokens", 0)
    )
    col3.metric("Total Tokens", total_tokens)
    col4.metric("Est. Cost (USD)", f"${float(detail.get('total_cost_usd', 0.0)):.4f}")

    if detail.get("error"):
        st.error(f"Run error: {detail['error']}")

    st.subheader("1. Top Candidate Files")
    candidates = detail.get("candidate_files") or []
    if candidates:
        st.dataframe(candidates, use_container_width=True)
    else:
        st.info("No candidate files were returned.")

    st.subheader("2. Root Cause Explanation & Line Citations")
    explanation = str(detail.get("root_cause_explanation") or "")
    if explanation:
        st.write(explanation)
    citations = detail.get("citations") or []
    if citations:
        for cite in citations:
            st.markdown(
                f"- `{cite['file_path']}:{cite['start_line']}-{cite['end_line']}`"
                f" — {cite.get('reason', '')}"
            )

    st.subheader("3. Proposed Patch & Tests (Unified Diff)")
    diff_text = str(detail.get("proposed_diff") or "")
    if diff_text:
        st.code(diff_text, language="diff")
    else:
        st.info("No diff was generated.")

    st.subheader("4. Isolated Sandbox Test Output")
    if sandbox_executed and tests_passed:
        st.success("Tests passed inside the isolated Docker sandbox.")
    elif sandbox_executed:
        st.error("Tests failed inside the isolated Docker sandbox.")
    else:
        st.warning("Sandbox tests did not execute.")

    test_output = str(detail.get("test_output") or "")
    if test_output:
        st.code(test_output, language="text")

    review_feedback = str(detail.get("review_feedback") or "")
    if review_feedback:
        st.subheader("5. Review Summary")
        st.write(review_feedback)

    steps = detail.get("steps") or []
    if steps:
        with st.expander("Step Telemetry (Tokens, Cost, Duration)"):
            st.dataframe(steps, use_container_width=True)


def _run_issue_investigation(
    *,
    api_base_url: str,
    api_key: str,
    issue_url: str,
    commit_sha: str | None,
    max_retries: int,
) -> None:
    created = submit_issue_run(
        api_base_url,
        issue_url,
        commit_sha=commit_sha or None,
        max_retries=max_retries,
        api_key=api_key or None,
    )
    run_id = str(created["run_id"])
    st.info(f"Started run `{run_id}` for `{issue_url}`")

    with st.status("Streaming agent progress...", expanded=True) as status_box:
        for event in stream_run_events(
            api_base_url,
            run_id,
            api_key=api_key or None,
        ):
            if event.event == "step":
                st.write(
                    f"Step {event.data.get('step_index')}: "
                    f"**{event.data.get('node_name')}** "
                    f"({event.data.get('duration_ms')} ms, "
                    f"cost=${event.data.get('cost_usd')})"
                )
            elif event.event == "done":
                status_box.update(
                    label=f"Run finished ({event.data.get('status')})",
                    state="complete",
                )
            elif event.event == "error":
                status_box.update(
                    label=f"Run failed: {event.data.get('error')}",
                    state="error",
                )

    detail = fetch_run_detail(api_base_url, run_id, api_key=api_key or None)
    _render_run_result(detail)


def _render_repo_overview(
    overview: dict[str, Any],
    *,
    api_base_url: str,
    api_key: str,
    max_retries: int,
) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Repository", f"{overview['owner']}/{overview['repo']}")
    c2.metric("Text Files", int(overview.get("total_files", 0)))
    c3.metric("Python Modules", len(overview.get("modules") or []))
    c4.metric("Open Issues", len(overview.get("open_issues") or []))

    st.caption(f"Commit SHA: `{overview.get('commit_sha', '')}`")

    lang_counts = overview.get("language_counts") or {}
    if lang_counts:
        st.write("**File extensions:**", ", ".join(f"`{k}`: {v}" for k, v in lang_counts.items()))

    diag_tab1, diag_tab2, mod_tab = st.tabs(
        ["Architecture Diagram", "Execution Flowchart", "Modules & Symbols"]
    )
    with diag_tab1:
        _render_mermaid(str(overview.get("mermaid_architecture", "")), height=420)
        with st.expander("Mermaid Architecture Source"):
            st.code(str(overview.get("mermaid_architecture", "")), language="mermaid")

    with diag_tab2:
        _render_mermaid(str(overview.get("mermaid_flowchart", "")), height=420)
        with st.expander("Mermaid Flowchart Source"):
            st.code(str(overview.get("mermaid_flowchart", "")), language="mermaid")

    with mod_tab:
        modules = overview.get("modules") or []
        if modules:
            table_rows = [
                {
                    "file_path": m["file_path"],
                    "lines": m["line_count"],
                    "classes": ", ".join(m.get("classes") or []),
                    "functions": ", ".join(m.get("functions") or []),
                    "internal_imports": ", ".join(m.get("internal_imports") or []),
                }
                for m in modules
            ]
            st.dataframe(table_rows, use_container_width=True)
        else:
            st.info("No Python (`.py`) modules were found in this repository.")

    st.subheader("Open GitHub Issues")
    if overview.get("issues_error"):
        st.warning(f"Could not fetch open issues: {overview['issues_error']}")

    issues = overview.get("open_issues") or []
    if not issues:
        st.info("No open issues found for this repository.")
    else:
        for issue in issues:
            num = issue["number"]
            labels = ", ".join(issue.get("labels") or [])
            label_suffix = f" [{labels}]" if labels else ""
            col_info, col_btn = st.columns([4, 1])
            with col_info:
                st.markdown(f"**#{num}: {issue['title']}**{label_suffix} ({issue['url']})")
                if issue.get("body_preview"):
                    st.caption(issue["body_preview"])
            with col_btn:
                if st.button(f"Investigate #{num}", key=f"investigate_{num}"):
                    st.session_state["selected_issue_url"] = issue["url"]
                    st.session_state["selected_issue_commit"] = overview.get("commit_sha")

    selected_url = st.session_state.get("selected_issue_url")
    if selected_url:
        st.divider()
        st.subheader(f"Agent Investigation: {selected_url}")
        try:
            _run_issue_investigation(
                api_base_url=api_base_url,
                api_key=api_key,
                issue_url=selected_url,
                commit_sha=st.session_state.get("selected_issue_commit"),
                max_retries=max_retries,
            )
        except Exception as exc:
            st.error(f"Investigation failed: {exc}")
        finally:
            st.session_state["selected_issue_url"] = None


def main() -> None:
    st.set_page_config(page_title="RepoPilot", layout="wide")
    st.title("RepoPilot — GitHub Repo Explorer & Issue Agent")
    st.caption(
        "Paste a repository URL for its architecture diagram, flowchart, and open issues, "
        "or paste an issue URL directly. Never pushes or opens PRs."
    )

    with st.sidebar:
        api_base_url = st.text_input("FastAPI Base URL", value=DEFAULT_API_URL)
        api_key = st.text_input("API Key (optional)", value=DEFAULT_API_KEY, type="password")
        max_retries = st.slider("Max Patch/Test Retries", min_value=0, max_value=3, value=3)

    tab_explore, tab_issue = st.tabs(
        ["1. Explore Repo (Diagram + Issues)", "2. Investigate Issue URL"]
    )

    with tab_explore:
        with st.form("repo_explore_form"):
            repo_url = st.text_input(
                "Public GitHub Repository URL",
                placeholder="https://github.com/Kridha24/HomeMind-AI.git",
            )
            explore_commit = st.text_input(
                "Commit SHA (optional)",
                placeholder="Leave blank to inspect default branch HEAD",
                key="explore_commit",
            )
            explore_submitted = st.form_submit_button("Analyze Repo & Fetch Issues")

        if explore_submitted:
            if not repo_url.strip():
                st.error("Please enter a GitHub repository URL.")
            else:
                try:
                    with st.spinner("Cloning repository and building AST diagrams..."):
                        overview = explore_repository_api(
                            api_base_url,
                            repo_url,
                            commit_sha=explore_commit or None,
                            api_key=api_key or None,
                        )
                    st.session_state["repo_overview"] = overview
                    st.session_state["selected_issue_url"] = None
                except Exception as exc:
                    st.error(f"Explore failed: {exc}")

        if "repo_overview" in st.session_state:
            _render_repo_overview(
                st.session_state["repo_overview"],
                api_base_url=api_base_url,
                api_key=api_key,
                max_retries=max_retries,
            )

    with tab_issue:
        with st.form("issue_submit_form"):
            issue_url = st.text_input(
                "Public GitHub Issue URL",
                placeholder="https://github.com/pallets/click/issues/3362",
            )
            commit_sha = st.text_input(
                "Commit SHA (optional — defaults to default branch HEAD)",
                placeholder="Leave blank to use default branch HEAD",
            )
            submitted = st.form_submit_button("Investigate Issue")

        if submitted:
            if not issue_url.strip():
                st.error("Please enter a GitHub issue URL.")
            else:
                try:
                    _run_issue_investigation(
                        api_base_url=api_base_url,
                        api_key=api_key,
                        issue_url=issue_url,
                        commit_sha=commit_sha or None,
                        max_retries=max_retries,
                    )
                except Exception as exc:
                    st.error(f"Request failed: {exc}")


if __name__ == "__main__":
    main()
