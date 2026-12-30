"""Unit tests for Phase 6 production features: auth, rate limits, queue, logs, errors, health."""

from __future__ import annotations

import json
import logging
import time

import httpx
from fastapi import APIRouter
from fastapi.testclient import TestClient
from pydantic import SecretStr

from repopilot.agent.state import AgentRunResult
from repopilot.api.main import create_app
from repopilot.api.security import SlidingWindowRateLimiter
from repopilot.config import Settings
from repopilot.db.run_store import InMemoryRunStore
from repopilot.logging_config import JsonLogFormatter, request_id_var, run_id_var
from repopilot.ui.client import submit_issue_run


def _ok_result() -> AgentRunResult:
    return AgentRunResult(
        status="succeeded",
        issue_url="https://github.com/acme/demo/issues/1",
        commit_sha="a" * 40,
        candidate_files=[{"file_path": "app.py", "score": 1.0}],
        root_cause_explanation="Bug at line 1",
        citations=[],
        proposed_diff="--- a/app.py\n+++ b/app.py\n",
        modified_files=["app.py"],
        sandbox_executed=True,
        tests_passed=True,
        test_output="1 passed",
        review_feedback="Looks good",
        retry_count=0,
        budget_exceeded=False,
        total_prompt_tokens=10,
        total_completion_tokens=5,
        total_cost_usd=0.0,
        total_duration_ms=12.0,
        steps=[],
    )


def test_api_key_auth_enforced_and_accepts_header_or_bearer() -> None:
    cfg = Settings(
        _env_file=None,
        llm_provider="fake",
        embedding_provider="fake",
        require_auth=True,
        api_auth_key=SecretStr("super-secret-token"),
    )
    app = create_app(
        settings=cfg,
        executor=lambda req, on_step: ("Issue title", _ok_result()),
    )
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/health/ready").status_code == 200

        unauth = client.post("/runs", json={"issue_url": "https://github.com/acme/demo/issues/1"})
        assert unauth.status_code == 401
        assert unauth.json()["error"] == "http_error"

        bad = client.post(
            "/runs",
            json={"issue_url": "https://github.com/acme/demo/issues/1"},
            headers={"X-API-Key": "wrong"},
        )
        assert bad.status_code == 401

        ok_header = client.post(
            "/runs",
            json={"issue_url": "https://github.com/acme/demo/issues/1"},
            headers={"X-API-Key": "super-secret-token"},
        )
        assert ok_header.status_code == 202

        ok_bearer = client.get(
            "/runs",
            headers={"Authorization": "Bearer super-secret-token"},
        )
        assert ok_bearer.status_code == 200
        assert len(ok_bearer.json()) == 1


def test_rate_limiter_returns_429_and_retry_after() -> None:
    cfg = Settings(
        _env_file=None,
        llm_provider="fake",
        embedding_provider="fake",
        rate_limit_requests=2,
        rate_limit_window_seconds=60,
    )
    app = create_app(
        settings=cfg,
        executor=lambda req, on_step: ("Title", _ok_result()),
    )
    with TestClient(app) as client:
        payload = {"issue_url": "https://github.com/acme/demo/issues/1"}
        assert client.post("/runs", json=payload).status_code == 202
        assert client.post("/runs", json=payload).status_code == 202
        limited = client.post("/runs", json=payload)
        assert limited.status_code == 429
        assert "retry-after" in {k.lower() for k in limited.headers}


def test_rate_limiter_unit_window_rollover() -> None:
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=10)
    assert limiter.check("c1", now=100.0) == (True, 0)
    assert limiter.check("c1", now=102.0) == (True, 0)
    allowed, retry_after = limiter.check("c1", now=105.0)
    assert allowed is False
    assert retry_after >= 1
    assert limiter.check("c1", now=111.0) == (True, 0)


def test_bounded_job_queue_returns_503_when_full() -> None:
    def slow_executor(req, *, on_step):
        del req, on_step
        time.sleep(0.25)
        return "Slow", _ok_result()

    cfg = Settings(
        _env_file=None,
        llm_provider="fake",
        embedding_provider="fake",
        job_queue_max_size=1,
        job_worker_count=1,
        rate_limit_requests=50,
    )
    app = create_app(settings=cfg, executor=slow_executor)
    with TestClient(app) as client:
        payload = {"issue_url": "https://github.com/acme/demo/issues/1"}
        statuses = [client.post("/runs", json=payload).status_code for _ in range(4)]
        assert 503 in statuses


def test_structured_json_logging_scrubs_secrets_and_includes_context() -> None:
    formatter = JsonLogFormatter()
    req_tok = request_id_var.set("req-abc")
    run_tok = run_id_var.set("run-xyz")
    try:
        record = logging.LogRecord(
            name="repopilot.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="Using token sk-proj-abcdefghijklmnopqrstuvwxyz123456",
            args=(),
            exc_info=None,
        )
        record.extra_fields = {"token": "ghp_1234567890abcdefghijklmnop"}
        rendered = json.loads(formatter.format(record))
    finally:
        request_id_var.reset(req_tok)
        run_id_var.reset(run_tok)

    assert rendered["request_id"] == "req-abc"
    assert rendered["run_id"] == "run-xyz"
    assert "sk-proj-" not in rendered["message"]
    assert "[REDACTED_SECRET]" in rendered["message"]
    assert rendered["token"] == "[REDACTED_SECRET]"


def test_unhandled_error_and_degraded_readiness() -> None:
    cfg = Settings(_env_file=None, llm_provider="fake", embedding_provider="fake")
    app = create_app(settings=cfg, run_store=InMemoryRunStore())

    crash_router = APIRouter()

    @crash_router.get("/boom")
    def _boom() -> dict[str, str]:
        raise RuntimeError("sensitive db password in exception")

    app.include_router(crash_router)

    class BrokenEngine:
        def connect(self):
            raise RuntimeError("db down")

    app.state.db_engine = BrokenEngine()

    with TestClient(app, raise_server_exceptions=False) as client:
        ready = client.get("/health/ready")
        assert ready.status_code == 503
        assert ready.json()["status"] == "degraded"
        assert ready.json()["checks"]["database"] == "unreachable"

        boom = client.get("/boom")
        assert boom.status_code == 500
        body = boom.json()
        assert body["error"] == "internal_server_error"
        assert "sensitive db password" not in str(body)
        assert "X-Request-ID" in boom.headers


def test_ui_client_sends_api_key_header() -> None:
    seen_headers: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.update(dict(request.headers))
        return httpx.Response(
            202,
            json={
                "run_id": "r1",
                "status": "queued",
                "issue_url": "https://github.com/a/b/issues/1",
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    submit_issue_run(
        "http://localhost:8000",
        "https://github.com/a/b/issues/1",
        api_key="my-secret-key",
        client=client,
    )
    assert seen_headers.get("x-api-key") == "my-secret-key"


def test_readiness_returns_503_when_real_mode_lacks_docker() -> None:
    cfg = Settings(
        _env_file=None,
        llm_provider="ollama",
        embedding_provider="ollama",
    )
    app = create_app(settings=cfg, run_store=InMemoryRunStore())
    app.state.db_engine = None
    with TestClient(app) as client:
        ready = client.get("/health/ready")
        assert ready.status_code == 503
        body = ready.json()
        assert body["status"] == "degraded"
        assert body["checks"]["docker"] != "ok"
