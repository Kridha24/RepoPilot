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
