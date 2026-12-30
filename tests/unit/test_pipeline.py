"""Unit tests for git URL parsing, cloning, and end-to-end ingestion pipeline."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from repopilot.config import Settings
from repopilot.db.repository import InMemoryChunkStore
from repopilot.ingestion.git_client import GitError, parse_repo_url
from repopilot.ingestion.pipeline import ingest_repository
from repopilot.providers.fake import FakeEmbeddingProvider


def _git(repo_dir: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo_dir,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _create_sample_git_repo(repo_dir: Path) -> tuple[str, str]:
    repo_dir.mkdir(parents=True, exist_ok=True)
    _git(repo_dir, "init")
    _git(repo_dir, "config", "user.email", "dev@example.com")
    _git(repo_dir, "config", "user.name", "Dev")

    (repo_dir / "app").mkdir()
    (repo_dir / "app" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "app" / "math_utils.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n",
        encoding="utf-8",
    )
    (repo_dir / ".env").write_text("OPENAI_API_KEY=sk-secret-12345678901234567890\n")
    (repo_dir / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00")
    (repo_dir / "README.md").write_text("# Sample Repo\n", encoding="utf-8")

    _git(repo_dir, "add", ".")
    _git(repo_dir, "commit", "-m", "initial commit")
    first_sha = _git(repo_dir, "rev-parse", "HEAD")

    (repo_dir / "app" / "greeter.py").write_text(
        "class Greeter:\n    def hello(self, name: str) -> str:\n        return f'Hi {name}'\n",
        encoding="utf-8",
    )
    _git(repo_dir, "add", ".")
    _git(repo_dir, "commit", "-m", "add greeter")
    second_sha = _git(repo_dir, "rev-parse", "HEAD")

    return first_sha, second_sha


def test_parse_repo_url_validation(tmp_path: Path) -> None:
    https_info = parse_repo_url("https://github.com/octocat/Hello-World")
    assert https_info.owner == "octocat"
    assert https_info.name == "Hello-World"
    assert https_info.clone_url == "https://github.com/octocat/Hello-World.git"

    ssh_info = parse_repo_url("git@github.com:octocat/Hello-World.git")
    assert ssh_info.clone_url == "https://github.com/octocat/Hello-World.git"

    local_info = parse_repo_url(str(tmp_path))
    assert local_info.is_local is True

    with pytest.raises(GitError):
        parse_repo_url("ext::sh -c id")

    with pytest.raises(GitError):
        parse_repo_url("https://evil.example.com/owner/repo")


def test_ingest_repository_skips_secrets_binaries_and_reuses_cached_embeddings(
    tmp_path: Path,
) -> None:
    repo_dir = tmp_path / "sample_repo"
    first_sha, second_sha = _create_sample_git_repo(repo_dir)

    store = InMemoryChunkStore()
    embedder = FakeEmbeddingProvider(dimension=16)
    settings = Settings(_env_file=None, embedding_provider="fake", embedding_dim=16)

    # Index commit 1
    res1 = ingest_repository(
        str(repo_dir),
        commit_sha=first_sha,
        store=store,
        embedder=embedder,
        settings=settings,
    )
    assert res1.commit_sha == first_sha
    assert res1.files_indexed == 1
    assert res1.skip_reasons["secret_file"] == 1
    assert res1.skip_reasons["binary_extension"] == 1
    assert res1.skip_reasons["unsupported_language"] == 1
    assert res1.chunks_created == 1
    assert res1.chunks_reused == 0
    assert embedder.call_count == 1

    # Re-running the same commit skips work completely
    res1_repeat = ingest_repository(
        str(repo_dir),
        commit_sha=first_sha,
        store=store,
        embedder=embedder,
        settings=settings,
    )
    assert res1_repeat.already_indexed is True
    assert embedder.call_count == 1

    # Index commit 2: math_utils.py is unchanged so its chunk embedding is reused!
    res2 = ingest_repository(
        str(repo_dir),
        commit_sha=second_sha,
        store=store,
        embedder=embedder,
        settings=settings,
    )
    assert res2.commit_sha == second_sha
    assert res2.files_indexed == 2
    assert res2.chunks_created == 2
    assert res2.chunks_reused == 1
    assert embedder.call_count == 2

    assert res2.indexed_commit_id is not None
    stored = store.list_chunks(indexed_commit_id=res2.indexed_commit_id)
    assert [c.file_path for c in stored] == ["app/greeter.py", "app/math_utils.py"]
