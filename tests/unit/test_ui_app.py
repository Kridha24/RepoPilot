"""Streamlit AppTest and UI component tests for the redesigned RepoPilot frontend."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from repopilot.ui.client import ApiClientError, check_api_health, check_api_readiness
from repopilot.ui.diagrams import build_architecture_svg, build_flow_svg

APP_PATH = str(Path(__file__).resolve().parents[2] / "src" / "repopilot" / "ui" / "app.py")


def _sample_overview(owner: str = "pallets", repo: str = "click") -> dict[str, object]:
    return {
        "owner": owner,
        "repo": repo,
        "repo_url": f"https://github.com/{owner}/{repo}.git",
        "commit_sha": "9dacaac1234567890",
        "total_files": 12,
        "language_counts": {".py": 10, ".md": 2},
        "modules": [
            {
                "file_path": "src/repopilot/api/routes.py",
                "module_name": "repopilot.api.routes",
                "line_count": 120,
                "classes": [],
                "functions": ["health_check", "create_run"],
                "internal_imports": ["repopilot.api.schemas"],
                "external_imports": ["fastapi"],
            },
            {
                "file_path": "src/repopilot/api/schemas.py",
                "module_name": "repopilot.api.schemas",
                "line_count": 90,
                "classes": ["CreateRunRequest"],
                "functions": [],
                "internal_imports": [],
                "external_imports": ["pydantic"],
            },
        ],
        "external_deps": ["fastapi", "pydantic"],
        "mermaid_architecture": "flowchart LR\n  routes --> schemas",
        "mermaid_flowchart": "flowchart TD\n  user --> routes",
        "open_issues": [
            {
                "number": 47,
                "title": "Validate issue URL cleanly",
                "url": f"https://github.com/{owner}/{repo}/issues/47",
                "comments": 1,
                "labels": ["bug"],
                "body_preview": "Reject repo URLs on /runs cleanly.",
            }
        ],
        "issues_error": None,
    }


def test_apptest_initial_screen_example_fill_and_theme_toggle() -> None:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=10)
    assert not at.exception
    assert any("Explore a GitHub repository" in md.value for md in at.markdown)

    # Example URL button fills input without submitting backend call
    at.button(key="dash_fill_example").click().run(timeout=10)
    assert not at.exception
    assert at.session_state["repo_url_input"] == "https://github.com/pallets/click"
    assert at.session_state["repo_overview"] is None

    # Toggle dark theme and back without error
    at.sidebar.button(key="sidebar_theme_btn").click().run(timeout=10)
    assert not at.exception
    assert at.session_state["ui_theme"] == "dark"


def test_apptest_repo_analysis_explorer_chat_and_settings_host_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    explore_calls: list[str] = []

    def fake_explore(api_url: str, repo_url: str, **_kwargs):
        del api_url
        explore_calls.append(repo_url)
        if "other" in repo_url:
            return _sample_overview("acme", "other")
        return _sample_overview("pallets", "click")

    monkeypatch.setattr("repopilot.ui.views.shared.explore_repository_api", fake_explore)
    monkeypatch.setattr(
        "repopilot.ui.views.shared.check_api_health",
        lambda _url: {"status": "ok"},
    )
    monkeypatch.setattr(
        "repopilot.ui.views.shared.check_api_readiness",
        lambda _url: (200, {"status": "ready", "checks": {"database": "in_memory"}}),
    )

    at = AppTest.from_file(APP_PATH)
    at.run(timeout=10)

    # Fill and submit Dashboard form
    at.text_input(key="repo_url_input").input("https://github.com/pallets/click")
    at.button(key="FormSubmitter:dash_analyze_form-Analyze repository").click().run(timeout=10)
    assert not at.exception
    assert explore_calls == ["https://github.com/pallets/click"]
    assert at.session_state["active_commit_sha"] == "9dacaac1234567890"

    # Navigate to Repository Explorer & click Investigate on #47 -> Issue Investigator
    at.sidebar.button(key="nav_Repository Explorer").click().run(timeout=10)
    assert not at.exception
    at.button(key="exp_inv_47").click().run(timeout=10)
    assert not at.exception
    assert at.session_state["ui_page"] == "Issue Investigator"
    assert at.session_state["issue_url_input"] == "https://github.com/pallets/click/issues/47"

    # Test Ask RepoPilot chat + validated citations cleanly via AppTest
    monkeypatch.setattr(
        "repopilot.ui.views.chat.chat_repository_api",
        lambda *_args, **_kwargs: {
            "conversation_id": "conv-1",
            "repo_id": "repo-1",
            "commit_sha": "9dacaac1234567890",
            "answer": (
                "Authentication uses `require_api_auth`.\n"
                "```python\ndef require_api_auth(): pass\n```"
            ),
            "insufficient_evidence": False,
            "citations": [
                {
                    "file_path": "src/repopilot/api/security.py",
                    "symbol_name": "require_api_auth",
                    "start_line": 54,
                    "end_line": 76,
                    "reason": "Checks API key",
                }
            ],
            "rejected_citations_count": 0,
            "metrics": {"retrieval_latency_ms": 4.2, "llm_latency_ms": 12.1, "total_tokens": 50},
        },
    )
    at.session_state["rag_repo_id"] = "repo-1"
    at.session_state["rag_status"] = {
        "repo_id": "repo-1",
        "status": "ready",
        "commit_sha": "9dacaac1234567890",
        "chunks_count": 12,
        "embedding_model": "fake-embedding",
    }
    at.sidebar.button(key="nav_Ask RepoPilot").click().run(timeout=10)
    assert not at.exception
    at.button(key="chat_suggest_0").click().run(timeout=10)
    assert not at.exception
    assert len(at.session_state["chat_history"]) == 2
    assert any("src/repopilot/api/security.py" in md.value for md in at.markdown)

    # Changing API host in Settings via real form clears API key & repo state
    at.sidebar.button(key="nav_Settings").click().run(timeout=10)
    assert not at.exception
    at.text_input[0].input("http://other-host:9000")
    at.text_input[1].input("secret-on-host-a")
    for btn in at.button:
        if btn.label == "Save connection settings":
            btn.click().run(timeout=10)
            break
    assert not at.exception
    assert at.session_state["api_key"] == ""
    assert at.session_state["repo_overview"] is None
    assert at.session_state["chat_history"] == []


def test_diagrams_are_safe_svg_and_client_handles_offline_errors() -> None:
    overview = _sample_overview()
    for mode in ("light", "dark"):
        arch_svg = build_architecture_svg(overview, theme_mode=mode)
        flow_svg = build_flow_svg(overview, theme_mode=mode)
        assert arch_svg.startswith("<svg") and "<script" not in arch_svg.lower()
        assert flow_svg.startswith("<svg") and "<script" not in flow_svg.lower()
        assert "routes.py" in arch_svg

    empty_svg = build_architecture_svg({"modules": []}, theme_mode="light")
    assert "No Python modules detected" in empty_svg

    def failing_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    offline_client = httpx.Client(transport=httpx.MockTransport(failing_handler))
    with pytest.raises(ApiClientError, match="Unable to reach the RepoPilot API server"):
        check_api_health("http://localhost:8000", client=offline_client)

    def degraded_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"status": "degraded", "checks": {"docker": "missing"}})

    degraded_client = httpx.Client(transport=httpx.MockTransport(degraded_handler))
    code, payload = check_api_readiness("http://localhost:8000", client=degraded_client)
    assert code == 503
    assert payload["status"] == "degraded"
