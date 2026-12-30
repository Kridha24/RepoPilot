"""Unit tests for the Phase 2 retrieval CLI and issue-to-files flow."""

from __future__ import annotations

import subprocess
from pathlib import Path

import httpx
import pytest

from repopilot.config import Settings
from repopilot.db.repository import InMemoryChunkStore
from repopilot.providers.fake import FakeEmbeddingProvider
from repopilot.retrieval.cli import main as retrieve_cli_main
from repopilot.retrieval.service import RetrievalConfig, retrieve_for_issue_url


def _make_repo(repo_dir: Path) -> None:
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
    for idx in range(12):
        (repo_dir / f"module_{idx:02d}.py").write_text(
            f"def func_{idx}(value: int) -> int:\n    return value + {idx}\n",
            encoding="utf-8",
        )
    (repo_dir / "rate_limiter.py").write_text(
        "def check_rate_limit(user_id: str, max_requests: int) -> bool:\n"
        "    if max_requests <= 0:\n"
        "        raise ValueError('max_requests must be positive')\n"
        "    return True\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo_dir, check=True, capture_output=True)


def test_retrieve_for_issue_url_returns_top_10_files(tmp_path: Path) -> None:
    repo_dir = tmp_path / "demo_repo"
    _make_repo(repo_dir)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/repos/acme/demo/issues/42":
            return httpx.Response(
                200,
                json={
                    "title": "check_rate_limit crashes with zero max_requests",
                    "body": "Calling check_rate_limit raises ValueError.",
                },
            )
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    store = InMemoryChunkStore()
    embedder = FakeEmbeddingProvider(dimension=32)
    settings = Settings(_env_file=None, embedding_provider="fake", embedding_dim=32)

    result = retrieve_for_issue_url(
        "https://github.com/acme/demo/issues/42",
        store=store,
        embedder=embedder,
        repo_source=str(repo_dir),
        settings=settings,
        config=RetrievalConfig(mode="hybrid", top_k_files=10),
        github_client=client,
    )
    assert len(result.retrieval.files) == 10
    assert result.retrieval.files[0].file_path == "rate_limiter.py"


def test_retrieve_cli_dry_run_prints_top_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: object,
) -> None:
    repo_dir = tmp_path / "cli_demo"
    _make_repo(repo_dir)

    from repopilot.retrieval import service as svc_mod
    from repopilot.retrieval.github_issue import GitHubIssue

    monkeypatch.setattr(
        svc_mod,
        "fetch_github_issue",
        lambda url, **_kwargs: GitHubIssue(
            owner="acme",
            repo="cli_demo",
            number=5,
            url=url,
            title="Bug in check_rate_limit",
            body="max_requests validation fails",
        ),
    )

    exit_code = retrieve_cli_main(
        [
            "https://github.com/acme/cli_demo/issues/5",
            "--repo-path",
            str(repo_dir),
            "--dry-run",
            "--top-k",
            "10",
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    assert "Top 10 files" in captured.out
    assert "rate_limiter.py" in captured.out
