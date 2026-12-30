"""FastAPI endpoint tests for Phase 1 Repository RAG routes."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from fastapi.testclient import TestClient
from pydantic import SecretStr

from repopilot.api.main import create_app
from repopilot.config import Settings
from repopilot.providers.base import ChatMessage, LLMResponse, ProviderError, TokenUsage
from repopilot.providers.fake import FakeEmbeddingProvider


def _make_local_git_repo(repo_dir: Path) -> str:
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
    (repo_dir / "router.py").write_text(
        "def dispatch(path: str) -> str:\n    return f'route:{path}'\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo_dir, check=True, capture_output=True)
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


class _GroundedFakeLLM:
    model_name = "grounded-fake"

    def __init__(self, *, should_fail: bool = False) -> None:
        self.should_fail = should_fail

    def complete(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        del messages, temperature, max_tokens
        if self.should_fail:
            raise ProviderError("Model backend timeout")
        payload = {
            "answer": "dispatch in router.py formats the requested route string.",
            "insufficient_evidence": False,
            "citations": [
                {
                    "file_path": "router.py",
                    "symbol_name": "dispatch",
                    "start_line": 1,
                    "end_line": 2,
                    "reason": "Route formatter",
                }
            ],
        }
        return LLMResponse(
            content=json.dumps(payload),
            model=self.model_name,
            usage=TokenUsage(prompt_tokens=80, completion_tokens=20, cost_usd=0.0),
        )


def _wait_for_ready(client: TestClient, repo_id: str, headers: dict[str, str]) -> dict[str, object]:
    for _ in range(40):
        resp = client.get(f"/repositories/{repo_id}/status", headers=headers)
        assert resp.status_code == 200
        data = resp.json()
        if data["status"] in {"ready", "failed"}:
            return data
        time.sleep(0.05)
    raise AssertionError("Timed out waiting for repository indexing.")


def test_repository_rag_endpoints_end_to_end_with_auth_and_isolation(tmp_path: Path) -> None:
    repo_dir = tmp_path / "rag_api_repo"
    sha = _make_local_git_repo(repo_dir)

    cfg = Settings(
        _env_file=None,
        llm_provider="fake",
        embedding_provider="fake",
        embedding_dim=16,
        require_auth=True,
        api_auth_key=SecretStr("rag-secret-key"),
        rate_limit_requests=20,
    )
    app = create_app(
        settings=cfg,
        embedder=FakeEmbeddingProvider(dimension=16),
        llm=_GroundedFakeLLM(),
    )
    headers = {"X-API-Key": "rag-secret-key"}

    with TestClient(app) as client:
        # Auth enforced
        assert (
            client.post("/repositories/index", json={"repo_url": str(repo_dir)}).status_code == 401
        )

        # Invalid URL rejected cleanly
        bad_url = client.post(
            "/repositories/index",
            json={"repo_url": "https://evil.example.com/a/b"},
            headers=headers,
        )
        assert bad_url.status_code == 422

        # Enqueue indexing
        idx_resp = client.post(
            "/repositories/index",
            json={"repo_url": str(repo_dir), "commit_sha": sha},
            headers=headers,
        )
        assert idx_resp.status_code == 202
        repo_id = idx_resp.json()["repo_id"]

        status_data = _wait_for_ready(client, repo_id, headers)
        assert status_data["status"] == "ready"
        assert status_data["files_indexed"] == 1
        assert status_data["chunks_count"] == 1
        assert "parse_ms" in status_data["metrics"]

        # List indexed files without re-indexing
        files_resp = client.get(f"/repositories/{repo_id}/files", headers=headers)
        assert files_resp.status_code == 200
        files_data = files_resp.json()
        assert files_data["total_files"] == 1
        assert files_data["files"][0]["file_path"] == "router.py"
        assert files_data["files"][0]["symbols"][0]["symbol_name"] == "dispatch"

        # Fetch stored syntax-highlighted source preview for indexed file
        file_prev = client.get(
            f"/repositories/{repo_id}/file",
            params={"path": "router.py"},
            headers=headers,
        )
        assert file_prev.status_code == 200
        assert "def dispatch" in file_prev.json()["content"]
        assert (
            client.get(
                f"/repositories/{repo_id}/file",
                params={"path": "../secret.py"},
                headers=headers,
            ).status_code
            == 404
        )

        # Chat turn 1
        chat_resp = client.post(
            f"/repositories/{repo_id}/chat",
            json={"question": "How does dispatch work?", "language": "en"},
            headers=headers,
        )
        assert chat_resp.status_code == 200
        chat_data = chat_resp.json()
        conv_id = chat_data["conversation_id"]
        assert "dispatch" in chat_data["answer"]
        assert chat_data["citations"][0]["file_path"] == "router.py"
        assert chat_data["metrics"]["total_response_ms"] >= 0.0

        # Conversations history endpoint
        convs_resp = client.get(f"/repositories/{repo_id}/conversations", headers=headers)
        assert convs_resp.status_code == 200
        convs = convs_resp.json()
        assert len(convs) == 1
        assert convs[0]["conversation_id"] == conv_id
        assert len(convs[0]["messages"]) == 2

        # Delete repository cascades everything
        del_resp = client.delete(f"/repositories/{repo_id}", headers=headers)
        assert del_resp.status_code == 200
        assert del_resp.json() == {"deleted": True, "repo_id": repo_id}
        assert client.get(f"/repositories/{repo_id}/status", headers=headers).status_code == 404


def test_repository_chat_returns_502_on_llm_error_and_409_when_unindexed(tmp_path: Path) -> None:
    repo_dir = tmp_path / "rag_err_repo"
    sha = _make_local_git_repo(repo_dir)

    cfg = Settings(_env_file=None, llm_provider="fake", embedding_provider="fake", embedding_dim=16)
    app = create_app(
        settings=cfg,
        embedder=FakeEmbeddingProvider(dimension=16),
        llm=_GroundedFakeLLM(should_fail=True),
    )

    with TestClient(app) as client:
        idx_resp = client.post(
            "/repositories/index",
            json={"repo_url": str(repo_dir), "commit_sha": sha},
        )
        repo_id = idx_resp.json()["repo_id"]
        _wait_for_ready(client, repo_id, {})

        chat_resp = client.post(
            f"/repositories/{repo_id}/chat",
            json={"question": "Explain dispatch"},
        )
        assert chat_resp.status_code == 502
        assert "Model provider error" in chat_resp.json()["detail"]

        # Unindexed repo returns 409 on /files and /chat
        new_repo_id = app.state.rag_manager._chunk_store.get_or_create_repository(
            owner="acme",
            name="pending-repo",
            url="https://github.com/acme/pending-repo.git",
        )
        app.state.rag_manager._rag_store.register_repository(
            repo_id=str(new_repo_id),
            owner="acme",
            name="pending-repo",
            repo_url="https://github.com/acme/pending-repo.git",
        )
        assert client.get(f"/repositories/{new_repo_id}/files").status_code == 409
        assert (
            client.post(
                f"/repositories/{new_repo_id}/chat",
                json={"question": "hi"},
            ).status_code
            == 409
        )


def test_openapi_routes_and_cloud_ready_startup_without_ml_imports(monkeypatch) -> None:
    import builtins
    import importlib

    real_import = builtins.__import__

    def _forbid_ml(name: str, *args, **kwargs):
        root = name.split(".", 1)[0]
        if root in {"torch", "transformers", "sentence_transformers", "bitsandbytes"}:
            raise AssertionError(f"ML dependency '{name}' must not be imported at startup")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _forbid_ml)
    importlib.import_module("repopilot.api.main")
    importlib.import_module("repopilot.ui.app")

    cfg = Settings(_env_file=None, llm_provider="fake", embedding_provider="fake")
    app = create_app(settings=cfg)
    with TestClient(app) as client:
        openapi = client.get("/openapi.json").json()
        expected_paths = {
            "/health",
            "/health/ready",
            "/runs",
            "/runs/{run_id}",
            "/runs/{run_id}/stream",
            "/repos/explore",
            "/repositories/index",
            "/repositories/{repo_id}/status",
            "/repositories/{repo_id}/files",
            "/repositories/{repo_id}/chat",
            "/repositories/{repo_id}/conversations",
            "/repositories/{repo_id}",
        }
        assert expected_paths.issubset(openapi["paths"].keys())
