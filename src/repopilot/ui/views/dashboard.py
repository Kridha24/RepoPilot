"""Dashboard view: repository entry, overview hero strip, metrics, and status."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from repopilot.ui.client import ApiClientError
from repopilot.ui.diagrams import build_architecture_svg
from repopilot.ui.state import EXAMPLE_REPO_URL, clear_workspace_context
from repopilot.ui.theme import status_badge_html
from repopilot.ui.views.shared import (
    analyze_and_store_repository,
    refresh_api_connection_status,
    sync_rag_status_and_files,
    trigger_repository_index,
    validate_repo_input,
)


def _fill_example_repo() -> None:
    st.session_state["repo_url_input"] = EXAMPLE_REPO_URL


def _render_api_banner() -> None:
    health = st.session_state.get("api_health")
    readiness = st.session_state.get("api_readiness")
    c_left, c_right = st.columns([4, 1])
    with c_left:
        if health is None:
            st.markdown(
                status_badge_html("API connection not checked", tone="neutral")
                + " <small>Click Check API to inspect FastAPI health.</small>",
                unsafe_allow_html=True,
            )
        elif not health.get("reachable"):
            st.markdown(
                status_badge_html("API unreachable", tone="err")
                + f" <small>{html.escape(str(health.get('error', '')))}</small>",
                unsafe_allow_html=True,
            )
        else:
            ready_status = (
                str((readiness or {}).get("detail", {}).get("status", "reachable"))
                if readiness
                else "reachable"
            )
            tone = "ok" if ready_status == "ready" else "warn"
            st.markdown(
                status_badge_html(f"API {ready_status}", tone=tone)
                + f" <small>{html.escape(str(st.session_state['api_base_url']))}</small>",
                unsafe_allow_html=True,
            )
    with c_right:
        if st.button("Check API", key="dash_check_api", use_container_width=True):
            refresh_api_connection_status()
            st.rerun()


def render_dashboard_view() -> None:
    """Render first-visit workspace opener or populated repository dashboard."""
    _render_api_banner()

    overview: dict[str, Any] | None = st.session_state.get("repo_overview")
    rag_status: dict[str, Any] | None = st.session_state.get("rag_status")

    if overview is None and rag_status is None:
        with st.container(border=True, key="dash_open_repo_card"):
            st.markdown("## Explore a GitHub repository")
            st.caption(
                "Analyze repository architecture, index Python modules for RAG Q&A, "
                "or investigate open GitHub issues."
            )

            col_ex, _ = st.columns([1.4, 3])
            with col_ex:
                st.button(
                    "Load example repository URL",
                    key="dash_fill_example",
                    on_click=_fill_example_repo,
                )

            with st.form("dash_analyze_form"):
                repo_url = st.text_input(
                    "Public GitHub repository URL",
                    key="repo_url_input",
                    placeholder=EXAMPLE_REPO_URL,
                )
                with st.expander("Advanced options"):
                    commit_sha = st.text_input(
                        "Commit SHA (optional — defaults to default branch HEAD)",
                        key="commit_sha_input",
                    )
                submitted = st.form_submit_button("Analyze repository", type="primary")

            if submitted:
                err = validate_repo_input(repo_url)
                if err:
                    st.error(err)
                else:
                    try:
                        with st.spinner("Cloning repository and running AST analysis..."):
                            analyze_and_store_repository(repo_url, commit_sha)
                        st.rerun()
                    except ApiClientError as exc:
                        st.error(str(exc))
        return

    owner = str((overview or rag_status or {}).get("owner", ""))
    repo_name = str(
        (overview or rag_status or {}).get("name") or (overview or {}).get("repo") or ""
    )
    commit_sha = str(
        (rag_status or {}).get("commit_sha")
        or (overview or {}).get("commit_sha")
        or st.session_state.get("active_commit_sha")
        or ""
    )
    short_sha = commit_sha[:7] if commit_sha else "HEAD"
    idx_state = str((rag_status or {}).get("status", "not_indexed"))

    badges = [
        status_badge_html(f"commit {short_sha}", tone="neutral"),
        status_badge_html("Python", tone="soft"),
    ]
    if overview is not None:
        badges.append(status_badge_html("Explored", tone="ok"))
    if idx_state == "ready":
        badges.append(status_badge_html("RAG Indexed", tone="ok"))
    elif idx_state in {"queued", "indexing"}:
        badges.append(status_badge_html(f"Indexing: {idx_state}", tone="warn"))
    elif idx_state == "failed":
        badges.append(status_badge_html("Indexing failed", tone="err"))
    else:
        badges.append(status_badge_html("Not indexed", tone="neutral"))

    col_hero, col_cta1, col_cta2 = st.columns([4, 1.3, 1.3])
    with col_hero:
        st.markdown(
            f'<h1 class="rp-hero-title"><span class="rp-hero-owner">{html.escape(owner)} / '
            f"</span>{html.escape(repo_name)}</h1>"
            f'<div class="rp-meta-row">{"".join(badges)}</div>',
            unsafe_allow_html=True,
        )
    with col_cta1:
        if idx_state != "ready":
            if st.button(
                "Index repository",
                type="primary",
                key="dash_index_btn",
                use_container_width=True,
            ):
                try:
                    if trigger_repository_index():
                        sync_rag_status_and_files()
                        st.rerun()
                except ApiClientError as exc:
                    st.error(str(exc))
        else:
            if st.button(
                "Ask RepoPilot",
                type="primary",
                key="dash_ask_btn",
                use_container_width=True,
            ):
                st.session_state["ui_page"] = "Ask RepoPilot"
                st.rerun()
    with col_cta2:
        if st.button("Switch repo", key="dash_switch_btn", use_container_width=True):
            clear_workspace_context()
            st.rerun()

    if idx_state in {"queued", "indexing"}:
        if st.button("Refresh indexing status", key="dash_refresh_idx"):
            try:
                sync_rag_status_and_files()
                st.rerun()
            except ApiClientError as exc:
                st.error(str(exc))
    elif idx_state == "failed" and rag_status and rag_status.get("error"):
        st.error(f"Indexing failed: {rag_status['error']}")

    # Strict separation: explored counts vs indexed chunk counts!
    total_files_val = (
        str(overview.get("total_files", "—"))
        if overview is not None
        else str((rag_status or {}).get("files_indexed", "—"))
    )
    py_modules_val = (
        str(len(overview.get("modules") or []))
        if overview is not None
        else str((rag_status or {}).get("files_indexed", "—"))
    )
    chunks_val = (
        str(rag_status.get("chunks_count", 0))
        if rag_status is not None and idx_state == "ready"
        else "Not indexed"
    )
    if overview is not None:
        issues_val = (
            "Unavailable"
            if overview.get("issues_error")
            else str(len(overview.get("open_issues") or []))
        )
    else:
        issues_val = "Not fetched"

    stat_cards = [
        ("Total text files", total_files_val),
        ("Python modules", py_modules_val),
        ("Indexed chunks", chunks_val),
        ("Open issues", issues_val),
    ]
    stat_html = "".join(
        f'<div class="rp-stat"><div class="rp-stat-label">{lbl}</div>'
        f'<div class="rp-stat-val">{html.escape(val)}</div></div>'
        for lbl, val in stat_cards
    )
    st.markdown(f'<div class="rp-statbar">{stat_html}</div>', unsafe_allow_html=True)

    if overview is not None:
        with st.container(border=True, key="dash_arch_preview"):
            c_title, c_btn = st.columns([4, 1.3])
            c_title.subheader("Architecture overview")
            if c_btn.button("Open Explorer", key="dash_open_explorer", use_container_width=True):
                st.session_state["ui_page"] = "Repository Explorer"
                st.rerun()

            svg = build_architecture_svg(overview, theme_mode=str(st.session_state["ui_theme"]))
            st.markdown(f'<div class="rp-diagram-scroll">{svg}</div>', unsafe_allow_html=True)

        open_issues = overview.get("open_issues") or []
        with st.container(border=True, key="dash_issues_preview"):
            c_it, c_ib = st.columns([4, 1.3])
            c_it.subheader(f"Open issues ({len(open_issues)})")
            if c_ib.button("View all issues", key="dash_view_issues", use_container_width=True):
                st.session_state["ui_page"] = "Issue Investigator"
                st.rerun()
            if overview.get("issues_error"):
                st.warning(f"GitHub issues unavailable: {overview['issues_error']}")
            elif not open_issues:
                st.info("No open GitHub issues found on this repository.")
            else:
                for item in open_issues[:3]:
                    col_l, col_r = st.columns([4.5, 1])
                    col_l.markdown(f"**#{item['number']}** · {item['title']}")
                    if col_r.button("Investigate", key=f"dash_inv_{item['number']}"):
                        st.session_state["selected_issue_url"] = item["url"]
                        st.session_state["selected_issue_commit"] = commit_sha
                        st.session_state["ui_page"] = "Issue Investigator"
                        st.rerun()
