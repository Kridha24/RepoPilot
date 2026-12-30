"""Modular Streamlit workspace views."""

from repopilot.ui.views.chat import render_chat_view
from repopilot.ui.views.dashboard import render_dashboard_view
from repopilot.ui.views.explorer import render_explorer_view
from repopilot.ui.views.issues import render_issues_view
from repopilot.ui.views.runs import render_runs_view
from repopilot.ui.views.settings import render_settings_view

__all__ = [
    "render_chat_view",
    "render_dashboard_view",
    "render_explorer_view",
    "render_issues_view",
    "render_runs_view",
    "render_settings_view",
]
