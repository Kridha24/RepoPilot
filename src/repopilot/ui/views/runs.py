"""Agent Runs history view: inspect past runs, statuses, diffs, and sandbox verification."""

from __future__ import annotations

import streamlit as st

from repopilot.ui.client import ApiClientError, fetch_run_detail, list_runs_api
from repopilot.ui.views.shared import render_run_detail_panel


def render_runs_view() -> None:
    """List persisted or in-memory agent runs and inspect individual execution details."""
    st.markdown("## Agent Runs")

    c_filter, c_refresh = st.columns([3, 1])
    status_filter = c_filter.selectbox(
        "Filter by status",
        ["All", "succeeded", "failed", "running", "queued", "budget_exceeded"],
        key="runs_status_filter",
    )
    if c_refresh.button("Refresh runs", key="runs_refresh_btn", use_container_width=True):
        try:
            st.session_state["runs_list"] = list_runs_api(
                str(st.session_state["api_base_url"]),
                limit=30,
                api_key=str(st.session_state.get("api_key", "")) or None,
            )
        except ApiClientError as exc:
            st.error(str(exc))

    runs = list(st.session_state.get("runs_list") or [])
    if not runs:
        try:
            runs = list_runs_api(
                str(st.session_state["api_base_url"]),
                limit=30,
                api_key=str(st.session_state.get("api_key", "")) or None,
            )
            st.session_state["runs_list"] = runs
        except ApiClientError as exc:
            st.warning(f"Could not fetch runs from API: {exc}")
            runs = []

    if status_filter != "All":
        runs = [r for r in runs if str(r.get("status")) == status_filter]

    if not runs:
        st.info("No agent runs recorded matching the current filter.")
        return

    summary_rows = [
        {
            "run_id": r.get("run_id"),
            "status": r.get("status"),
            "issue_url": r.get("issue_url"),
            "tests_passed": r.get("tests_passed"),
            "sandbox_executed": r.get("sandbox_executed"),
            "cost_usd": r.get("total_cost_usd", 0.0),
        }
        for r in runs
    ]
    st.dataframe(summary_rows, use_container_width=True)

    run_ids = [str(r["run_id"]) for r in runs if r.get("run_id")]
    selected_id = st.selectbox("Inspect run details", run_ids, key="runs_select_id")
    if selected_id and st.button("Load run details", type="primary", key="runs_load_btn"):
        try:
            detail = fetch_run_detail(
                str(st.session_state["api_base_url"]),
                selected_id,
                api_key=str(st.session_state.get("api_key", "")) or None,
            )
            st.session_state["active_run_detail"] = detail
        except ApiClientError as exc:
            st.error(str(exc))

    detail = st.session_state.get("active_run_detail")
    if detail:
        st.divider()
        render_run_detail_panel(detail)
