"""Session state lifecycle, host-change secret clearing, and navigation state."""

from __future__ import annotations

import os
from urllib.parse import urlparse

import streamlit as st

NAV_PAGES: tuple[str, ...] = (
    "Dashboard",
    "Repository Explorer",
    "Ask RepoPilot",
    "Issue Investigator",
    "Agent Runs",
    "Settings",
)

DEFAULT_API_URL = os.getenv("REPOPILOT_API_URL", "http://localhost:8000")
DEFAULT_API_KEY = os.getenv("API_AUTH_KEY", "")
EXAMPLE_REPO_URL = "https://github.com/pallets/click"
EXAMPLE_ISSUE_URL = "https://github.com/pallets/click/issues/3362"


def _host_key(url: str) -> str:
    parsed = urlparse(url.strip())
    return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"


def init_session_state() -> None:
    """Initialize required per-session UI state safely without touching external globals."""
    defaults: dict[str, object] = {
        "ui_page": "Dashboard",
        "ui_theme": "light",
        "api_base_url": DEFAULT_API_URL,
        "api_host_key": _host_key(DEFAULT_API_URL),
        "api_key": DEFAULT_API_KEY,
        "max_retries": 3,
        "repo_url_input": "",
        "commit_sha_input": "",
        "active_repo_url": "",
        "active_commit_sha": "",
        "repo_overview": None,
        "rag_repo_id": "",
        "rag_status": None,
        "rag_files": None,
        "rag_file_preview": None,
        "rag_conversation_id": None,
        "chat_history": [],
        "selected_issue_url": "",
        "selected_issue_commit": "",
        "active_run_detail": None,
        "runs_list": [],
        "recent_repos": [],
        "api_health": None,
        "api_readiness": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def clear_workspace_context(*, keep_recent: bool = True) -> None:
    """Clear repository-scoped exploration, RAG chat, and run state cleanly."""
    st.session_state["repo_overview"] = None
    st.session_state["rag_repo_id"] = ""
    st.session_state["rag_status"] = None
    st.session_state["rag_files"] = None
    st.session_state["rag_file_preview"] = None
    st.session_state["rag_conversation_id"] = None
    st.session_state["chat_history"] = []
    st.session_state["selected_issue_url"] = ""
    st.session_state["selected_issue_commit"] = ""
    st.session_state["active_run_detail"] = None
    if not keep_recent:
        st.session_state["recent_repos"] = []


def apply_connection_settings(new_base_url: str, new_api_key: str, max_retries: int) -> bool:
    """Update API connection settings, clearing credentials & state if the server host changes."""
    cleaned_url = new_base_url.strip().rstrip("/") or DEFAULT_API_URL
    old_host = str(st.session_state.get("api_host_key", ""))
    new_host = _host_key(cleaned_url)
    host_changed = bool(old_host and new_host and old_host != new_host)

    st.session_state["api_base_url"] = cleaned_url
    st.session_state["api_host_key"] = new_host
    st.session_state["max_retries"] = max(0, min(3, int(max_retries)))

    if host_changed:
        # Never forward credentials from one API host to another.
        st.session_state["api_key"] = ""
        st.session_state["api_health"] = None
        st.session_state["api_readiness"] = None
        clear_workspace_context(keep_recent=False)
        return True

    st.session_state["api_key"] = new_api_key.strip()
    return False


def record_recent_repository(repo_url: str, owner: str = "", repo: str = "") -> None:
    """Record a non-secret repository entry in session recent history."""
    cleaned = repo_url.strip()
    if not cleaned:
        return
    label = f"{owner}/{repo}" if owner and repo else cleaned
    existing = list(st.session_state.get("recent_repos") or [])
    filtered = [item for item in existing if item.get("repo_url") != cleaned]
    filtered.insert(0, {"repo_url": cleaned, "label": label})
    st.session_state["recent_repos"] = filtered[:6]
