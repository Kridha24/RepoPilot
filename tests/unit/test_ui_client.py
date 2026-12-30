"""Unit tests for the Streamlit UI SSE parser and API client helpers."""

from __future__ import annotations

import httpx
import pytest

import repopilot.ui.app as ui_app
from repopilot.ui.client import (
    ApiClientError,
    explore_repository_api,
    fetch_run_detail,
    iter_sse_events,
    stream_run_events,
    submit_issue_run,
)


def test_iter_sse_events_parses_frames() -> None:
    lines = [
        ": keepalive",
        "event: status",
        'data: {"status": "running"}',
        "",
        "event: step",
        'data: {"step_index": 1, "node_name": "understand_issue"}',
        "",
        "event: done",
        'data: {"status": "succeeded"}',
        "",
    ]
    events = list(iter_sse_events(lines))
    assert [e.event for e in events] == ["status", "step", "done"]
    assert events[1].data["node_name"] == "understand_issue"


def test_ui_client_http_calls_with_mock_transport() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/runs":
            return httpx.Response(
                202,
                json={
                    "run_id": "run-123",
                    "status": "queued",
                    "issue_url": "https://github.com/a/b/issues/1",
                },
            )
        if request.method == "GET" and request.url.path == "/runs/run-123":
            return httpx.Response(
                200,
                json={"run_id": "run-123", "status": "succeeded", "tests_passed": True},
            )
        if request.method == "GET" and request.url.path == "/runs/run-123/stream":
            sse_body = (
                'event: step\ndata: {"step_index": 1, "node_name": "search"}\n\n'
                'event: done\ndata: {"status": "succeeded"}\n\n'
            )
            return httpx.Response(200, text=sse_body)
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    created = submit_issue_run(
        "http://localhost:8000", "https://github.com/a/b/issues/1", client=client
    )
    assert created["run_id"] == "run-123"

    streamed = list(stream_run_events("http://localhost:8000", "run-123", client=client))
    assert [e.event for e in streamed] == ["step", "done"]

    detail = fetch_run_detail("http://localhost:8000", "run-123", client=client)
    assert detail["tests_passed"] is True
    assert callable(ui_app.main)


def test_explore_client_and_readable_api_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/repos/explore":
            return httpx.Response(
                200,
                json={
                    "owner": "acme",
                    "repo": "demo",
                    "mermaid_architecture": "flowchart LR",
                    "mermaid_flowchart": "flowchart TD",
                },
            )
        return httpx.Response(422, json={"detail": "Expected issue URL"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    res = explore_repository_api(
        "http://localhost:8000", "https://github.com/acme/demo", client=client
    )
    assert res["repo"] == "demo"

    with pytest.raises(ApiClientError, match="HTTP 422: Expected issue URL"):
        submit_issue_run("http://localhost:8000", "https://github.com/acme/demo", client=client)


def test_validate_issue_tab_input_catches_repo_urls_and_stale_404() -> None:
    repo_msg = ui_app.validate_issue_tab_input("https://github.com/Kridha24/HomeMind-AI.git")
    assert repo_msg is not None and "repository URL" in repo_msg
    assert ui_app.validate_issue_tab_input("https://github.com/pallets/click/issues/3362") is None

    def handler_404(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"detail": "Not Found"})

    client_404 = httpx.Client(transport=httpx.MockTransport(handler_404))
    with pytest.raises(ApiClientError, match="Restart `repopilot-api`"):
        explore_repository_api(
            "http://localhost:8000",
            "https://github.com/Kridha24/HomeMind-AI.git",
            client=client_404,
        )


def test_ui_rag_client_helpers() -> None:
    from repopilot.ui.client import (
        chat_repository_api,
        delete_repository_api,
        get_repository_status_api,
        index_repository_api,
        list_repository_conversations_api,
        list_repository_files_api,
    )

    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.url.path == "/repositories/index":
            return httpx.Response(202, json={"repo_id": "repo-1", "status": "queued"})
        if request.url.path == "/repositories/repo-1/status":
            return httpx.Response(200, json={"repo_id": "repo-1", "status": "ready"})
        if request.url.path == "/repositories/repo-1/files":
            return httpx.Response(200, json={"repo_id": "repo-1", "files": []})
        if request.url.path == "/repositories/repo-1/chat":
            return httpx.Response(
                200,
                json={"conversation_id": "c1", "answer": "Auth uses X-API-Key", "citations": []},
            )
        if request.url.path == "/repositories/repo-1/conversations":
            return httpx.Response(200, json=[{"conversation_id": "c1", "messages": []}])
        if request.method == "DELETE" and request.url.path == "/repositories/repo-1":
            return httpx.Response(200, json={"deleted": True, "repo_id": "repo-1"})
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    res_idx = index_repository_api("http://localhost:8000", "https://github.com/a/b", client=client)
    assert res_idx["status"] == "queued"
    assert (
        get_repository_status_api("http://localhost:8000", "repo-1", client=client)["status"]
        == "ready"
    )
    assert (
        list_repository_files_api("http://localhost:8000", "repo-1", client=client)["repo_id"]
        == "repo-1"
    )
    assert (
        chat_repository_api("http://localhost:8000", "repo-1", "How?", client=client)[
            "conversation_id"
        ]
        == "c1"
    )
    convs = list_repository_conversations_api("http://localhost:8000", "repo-1", client=client)
    assert len(convs) == 1
    deleted = delete_repository_api("http://localhost:8000", "repo-1", client=client)
    assert deleted["deleted"] is True
    assert calls == [
        ("POST", "/repositories/index"),
        ("GET", "/repositories/repo-1/status"),
        ("GET", "/repositories/repo-1/files"),
        ("POST", "/repositories/repo-1/chat"),
        ("GET", "/repositories/repo-1/conversations"),
        ("DELETE", "/repositories/repo-1"),
    ]
