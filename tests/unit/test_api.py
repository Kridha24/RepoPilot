"""Unit tests for FastAPI routes, background execution, and SSE streaming."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from pathlib import Path

from fastapi.testclient import TestClient

from repopilot.agent.graph import run_agent_for_issue
from repopilot.agent.state import AgentRunResult
from repopilot.agent.telemetry import StepLog
from repopilot.api.main import create_app
from repopilot.api.schemas import CreateRunRequest
from repopilot.config import Settings
from repopilot.db.repository import InMemoryChunkStore
from repopilot.db.run_store import InMemoryRunStore
from repopilot.providers.fake import FakeEmbeddingProvider, FakeLLMProvider
from repopilot.sandbox.docker_runner import FakeSandboxRunner, SandboxResult
from repopilot.ui.client import iter_sse_events


def _init_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "dev@example.com"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Dev"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    (repo_dir / "greeter.py").write_text(
        "def greet(name: str) -> str:\n    return f'Hi {name}'\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo_dir, check=True, capture_output=True)


def test_health_and_validation_and_not_found() -> None:
    app = create_app(
        executor=lambda req, on_step: ("title", None),  # type: ignore[arg-type, return-value]
        run_store=InMemoryRunStore(),
    )
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}

        bad_req = client.post("/runs", json={"issue_url": "https://github.com/a/b/pull/1"})
        assert bad_req.status_code == 422

        assert client.get("/runs/nonexistent").status_code == 404
        assert client.get("/runs/nonexistent/stream").status_code == 404


def test_submit_stream_and_fetch_completed_run(tmp_path: Path) -> None:
    repo_dir = tmp_path / "demo"
    _init_repo(repo_dir)

    def fake_executor(
        request: CreateRunRequest,
        *,
        on_step: Callable[[StepLog], None],
    ) -> tuple[str, AgentRunResult]:
        del request
        llm = FakeLLMProvider(
            responses=[
                json.dumps({"summary": "greet bug", "search_queries": ["greet"]}),
                json.dumps(
                    {
                        "root_cause": "greet lacks empty-name check on line 2.",
                        "citations": [
                            {
                                "file_path": "greeter.py",
                                "start_line": 1,
                                "end_line": 2,
                                "reason": "No guard",
                            }
                        ],
                        "plan": "Reject empty name",
                    }
                ),
                json.dumps(
                    {
                        "edits": [
                            {
                                "file_path": "greeter.py",
                                "search": "    return f'Hi {name}'",
                                "replace": (
                                    "    if not name:\n"
                                    "        raise ValueError('empty')\n"
                                    "    return f'Hi {name}'"
                                ),
                            }
                        ],
                        "test_files": [
                            {
                                "file_path": "tests/test_greeter.py",
                                "content": (
                                    "import pytest\nfrom greeter import greet\n\n"
                                    "def test_empty():\n"
                                    "    with pytest.raises(ValueError):\n"
                                    "        greet('')\n"
                                ),
                            }
                        ],
                        "test_paths": ["tests/test_greeter.py"],
                    }
                ),
                json.dumps({"summary": "Verified", "feedback": "Passed"}),
            ]
        )
        res = run_agent_for_issue(
            repo_url=str(repo_dir),
            issue_url="https://github.com/acme/demo/issues/10",
            issue_title="greet should reject empty string",
            issue_body="",
            store=InMemoryChunkStore(),
            embedder=FakeEmbeddingProvider(dimension=32),
            llm=llm,
            sandbox=FakeSandboxRunner(
                results=[
                    SandboxResult(
                        executed=True,
                        passed=False,
                        exit_code=1,
                        stdout="1 failed",
                        stderr="",
                        duration_ms=20.0,
                    ),
                    SandboxResult(
                        executed=True,
                        passed=True,
                        exit_code=0,
                        stdout="1 passed",
                        stderr="",
                        duration_ms=30.0,
                    ),
                ]
            ),
            settings=Settings(_env_file=None, embedding_provider="fake", embedding_dim=32),
            on_step=on_step,
        )
        return "greet should reject empty string", res

    app = create_app(executor=fake_executor, run_store=InMemoryRunStore())
    with TestClient(app) as client:
        create_resp = client.post(
            "/runs",
            json={"issue_url": "https://github.com/acme/demo/issues/10"},
        )
        assert create_resp.status_code == 202
        run_id = create_resp.json()["run_id"]

        with client.stream("GET", f"/runs/{run_id}/stream") as stream_resp:
            assert stream_resp.status_code == 200
            events = list(iter_sse_events(stream_resp.iter_lines()))

        event_types = [e.event for e in events]
        assert "step" in event_types
        assert event_types[-1] == "done"

        detail_resp = client.get(f"/runs/{run_id}")
        assert detail_resp.status_code == 200
        detail = detail_resp.json()
        assert detail["status"] == "succeeded"
        assert detail["tests_passed"] is True
        assert detail["citations"][0]["file_path"] == "greeter.py"
        assert "raise ValueError('empty')" in detail["proposed_diff"]
        assert "1 passed" in detail["test_output"]
        assert len(detail["steps"]) == 8


def test_executor_exception_emits_error_event() -> None:
    def failing_executor(request, *, on_step):
        del request, on_step
        raise RuntimeError("GitHub rate limit reached")

    app = create_app(executor=failing_executor, run_store=InMemoryRunStore())
    with TestClient(app) as client:
        run_id = client.post(
            "/runs",
            json={"issue_url": "https://github.com/acme/demo/issues/99"},
        ).json()["run_id"]

        with client.stream("GET", f"/runs/{run_id}/stream") as stream_resp:
            events = list(iter_sse_events(stream_resp.iter_lines()))

        assert events[-1].event == "error"
        assert "GitHub rate limit" in str(events[-1].data["error"])

        detail = client.get(f"/runs/{run_id}").json()
        assert detail["status"] == "failed"
        assert "GitHub rate limit" in detail["error"]
