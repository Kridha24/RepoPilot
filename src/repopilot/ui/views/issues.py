"""Issue Investigator view: submit public GitHub issues, stream SSE progress & inspect patches."""

from __future__ import annotations

import streamlit as st

from repopilot.ui.client import (
    ApiClientError,
    fetch_run_detail,
    stream_run_events,
    submit_issue_run,
)
from repopilot.ui.state import EXAMPLE_ISSUE_URL
from repopilot.ui.views.shared import render_run_detail_panel, validate_issue_input


def _fill_example_issue() -> None:
    st.session_state["issue_url_input"] = EXAMPLE_ISSUE_URL


def render_issues_view() -> None:
    """Render GitHub issue investigation form, live SSE stream timeline, and patch output."""
    st.markdown("## Issue Investigator")
    st.caption(
        "Submit a public GitHub issue URL to locate target files, trace root cause with "
        "line citations, propose a patch, and verify tests in an isolated Docker sandbox."
    )

    if st.session_state.get("selected_issue_url"):
        st.session_state["issue_url_input"] = st.session_state.pop("selected_issue_url")
    if st.session_state.get("selected_issue_commit"):
        st.session_state["issue_commit_input"] = st.session_state.pop("selected_issue_commit")

    col_ex, _ = st.columns([1.4, 3])
    col_ex.button(
        "Load example issue URL",
        key="issue_fill_example",
        on_click=_fill_example_issue,
    )

    with st.form("issue_investigate_form"):
        issue_url = st.text_input(
            "Public GitHub issue URL",
            key="issue_url_input",
            placeholder=EXAMPLE_ISSUE_URL,
        )
        with st.expander("Advanced options"):
            commit_sha = st.text_input(
                "Commit SHA (optional — defaults to default branch HEAD)",
                key="issue_commit_input",
            )
        submitted = st.form_submit_button("Investigate issue", type="primary")

    if submitted:
        err = validate_issue_input(issue_url)
        if err:
            st.error(err)
        else:
            api_url = str(st.session_state["api_base_url"])
            api_key = str(st.session_state.get("api_key", "")) or None
            max_retries = int(st.session_state.get("max_retries", 3))
            try:
                created = submit_issue_run(
                    api_url,
                    issue_url,
                    commit_sha=commit_sha.strip() or None,
                    max_retries=max_retries,
                    api_key=api_key,
                )
                run_id = str(created["run_id"])
                st.info(f"Started investigation run `{run_id}`")
                with st.status("Streaming agent progress...", expanded=True) as status_box:
                    for event in stream_run_events(api_url, run_id, api_key=api_key):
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
                detail = fetch_run_detail(api_url, run_id, api_key=api_key)
                st.session_state["active_run_detail"] = detail
            except ApiClientError as exc:
                st.error(str(exc))

    active_detail = st.session_state.get("active_run_detail")
    if active_detail:
        st.divider()
        render_run_detail_panel(active_detail)
