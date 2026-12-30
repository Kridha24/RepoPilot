"""RepoPilot developer platform UI (Streamlit) connected to FastAPI."""

from __future__ import annotations

import html

import streamlit as st

from repopilot.ui.client import ApiClientError
from repopilot.ui.state import NAV_PAGES, clear_workspace_context, init_session_state
from repopilot.ui.theme import apply_theme_css, brand_logo_svg, status_badge_html
from repopilot.ui.views import (
    render_chat_view,
    render_dashboard_view,
    render_explorer_view,
    render_issues_view,
    render_runs_view,
    render_settings_view,
)
from repopilot.ui.views.shared import (
    analyze_and_store_repository,
)
from repopilot.ui.views.shared import (
    validate_issue_input as validate_issue_tab_input,
)

__all__ = ["main", "validate_issue_tab_input"]


def _render_sidebar() -> None:
    with st.sidebar:
        st.markdown(
            f'<div class="rp-brand">{brand_logo_svg()}<span>RepoPilot</span></div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="rp-nav-cap">Workspace</div>', unsafe_allow_html=True)

        current = str(st.session_state["ui_page"])
        for page in NAV_PAGES:
            btn_type = "primary" if page == current else "secondary"
            if st.button(page, key=f"nav_{page}", type=btn_type, use_container_width=True):
                st.session_state["ui_page"] = page
                st.rerun()

        recent = list(st.session_state.get("recent_repos") or [])
        if recent:
            st.markdown('<div class="rp-nav-cap">Recent Repositories</div>', unsafe_allow_html=True)
            for idx, item in enumerate(recent):
                label = str(item.get("label") or item.get("repo_url", ""))
                url = str(item.get("repo_url", ""))
                if st.button(label, key=f"recent_{idx}", use_container_width=True):
                    try:
                        with st.spinner(f"Loading {label}..."):
                            analyze_and_store_repository(url)
                        st.session_state["ui_page"] = "Dashboard"
                        st.rerun()
                    except ApiClientError as exc:
                        st.error(str(exc))

        st.divider()
        theme_mode = str(st.session_state.get("ui_theme", "light"))
        theme_label = "Theme: Dark" if theme_mode == "dark" else "Theme: Light"
        if st.button(theme_label, key="sidebar_theme_btn", use_container_width=True):
            st.session_state["ui_theme"] = "dark" if theme_mode == "light" else "light"
            st.rerun()


def _render_topbar() -> None:
    page = str(st.session_state["ui_page"])
    active_url = str(st.session_state.get("active_repo_url", ""))
    health = st.session_state.get("api_health")

    if health is None:
        conn_badge = status_badge_html("API unchecked", tone="neutral")
    elif health.get("reachable"):
        conn_badge = status_badge_html("API reachable", tone="ok")
    else:
        conn_badge = status_badge_html("API offline", tone="err")

    repo_pill = (
        status_badge_html(active_url.replace("https://github.com/", ""), tone="soft")
        if active_url
        else ""
    )

    c_bar, c_open = st.columns([4.5, 1])
    c_bar.markdown(
        f"""
        <div class="rp-topbar">
          <div class="rp-breadcrumb">Workspace / <b>{html.escape(page)}</b></div>
          <div>{repo_pill} {conn_badge}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if c_open.button("Open repo", key="topbar_open_repo", use_container_width=True):
        clear_workspace_context()
        st.session_state["ui_page"] = "Dashboard"
        st.rerun()


def main() -> None:
    """Render the RepoPilot workspace UI."""
    st.set_page_config(page_title="RepoPilot · AI Developer Platform", layout="wide")
    init_session_state()
    apply_theme_css(str(st.session_state.get("ui_theme", "light")))

    _render_sidebar()
    _render_topbar()

    page = str(st.session_state["ui_page"])
    if page == "Dashboard":
        render_dashboard_view()
    elif page == "Repository Explorer":
        render_explorer_view()
    elif page == "Ask RepoPilot":
        render_chat_view()
    elif page == "Issue Investigator":
        render_issues_view()
    elif page == "Agent Runs":
        render_runs_view()
    elif page == "Settings":
        render_settings_view()
    else:
        render_dashboard_view()


if __name__ == "__main__":
    main()
