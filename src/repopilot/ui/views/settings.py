"""Settings view: FastAPI target, masked API key, retries, readiness checks & theme."""

from __future__ import annotations

import streamlit as st

from repopilot.ui.state import apply_connection_settings, clear_workspace_context
from repopilot.ui.views.shared import refresh_api_connection_status


def render_settings_view() -> None:
    """Configure API endpoint, masked key, retry budget, appearance, and recent repos."""
    st.markdown("## Settings")
    st.caption(
        "Credentials remain strictly scoped to your current browser session and are cleared "
        "automatically if you switch API hosts."
    )

    with st.form("settings_connection_form"):
        base_url = st.text_input(
            "FastAPI Base URL",
            value=str(st.session_state["api_base_url"]),
            help="Target RepoPilot FastAPI backend URL.",
        )
        api_key = st.text_input(
            "API Key (masked)",
            value=str(st.session_state.get("api_key", "")),
            type="password",
            help="Sent only as X-API-Key header to the configured host.",
        )
        max_retries = st.slider(
            "Max patch/test retries",
            min_value=0,
            max_value=3,
            value=int(st.session_state.get("max_retries", 3)),
        )
        save_btn = st.form_submit_button("Save connection settings", type="primary")

    if save_btn:
        host_switched = apply_connection_settings(base_url, api_key, max_retries)
        if host_switched:
            st.warning("API host changed: cleared cached API key and session workspace state.")
        else:
            st.success("Connection settings updated.")

    st.divider()
    st.subheader("Backend Health & Readiness")
    if st.button("Test /health and /health/ready", key="settings_test_health"):
        refresh_api_connection_status()

    health = st.session_state.get("api_health")
    readiness = st.session_state.get("api_readiness")
    if health is None:
        st.info("Click above to probe backend liveness and readiness.")
    elif not health.get("reachable"):
        st.error(f"Backend unreachable: {health.get('error')}")
    else:
        st.success(f"Liveness OK: {health.get('detail')}")
        if readiness:
            code = readiness.get("status_code")
            detail = readiness.get("detail")
            if code == 200:
                st.json(detail)
            else:
                st.warning(f"Readiness HTTP {code} (degraded):")
                st.json(detail)

    st.divider()
    st.subheader("Appearance & Session Workspace")
    c_theme, c_clear = st.columns(2)
    cur_theme = str(st.session_state.get("ui_theme", "light"))
    next_label = "Switch to Dark theme" if cur_theme == "light" else "Switch to Light theme"
    if c_theme.button(next_label, key="settings_theme_toggle", use_container_width=True):
        st.session_state["ui_theme"] = "dark" if cur_theme == "light" else "light"
        st.rerun()

    if c_clear.button("Reset workspace state", key="settings_reset_ws", use_container_width=True):
        clear_workspace_context(keep_recent=False)
        st.success("Workspace state and recent repositories cleared.")
