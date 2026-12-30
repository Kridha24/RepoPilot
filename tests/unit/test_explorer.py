"""Unit tests for the Repo Explorer analyzer, open issues fetcher, and API route."""

from __future__ import annotations

import subprocess
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from repopilot.api.main import create_app
from repopilot.config import Settings
from repopilot.db.run_store import InMemoryRunStore
from repopilot.explorer.analyzer import analyze_repository
from repopilot.explorer.issues import fetch_open_issues


def _git(repo_dir: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo_dir, check=True, capture_output=True)


def _create_multi_module_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    _git(repo_dir, "init")
    _git(repo_dir, "config", "user.email", "dev@example.com")
    _git(repo_dir, "config", "user.name", "Dev")

    (repo_dir / "pkg").mkdir()
    (repo_dir / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "pkg" / "db.py").write_text(
        "class Database:\n    def query(self) -> list[str]:\n        return []\n",
        encoding="utf-8",
    )
    (repo_dir / "pkg" / "app.py").write_text(
        "import fastapi\nfrom pkg.db import Database\n\n"
        "def run_app() -> Database:\n    return Database()\n",
        encoding="utf-8",
    )
    (repo_dir / ".env").write_text("SECRET=123\n", encoding="utf-8")
    (repo_dir / "README.md").write_text("# Demo\n", encoding="utf-8")

    _git(repo_dir, "add", ".")
    _git(repo_dir, "commit", "-m", "init")


def test_analyze_repository_builds_modules_edges_and_mermaid(tmp_path: Path) -> None:
    repo_dir = tmp_path / "demo_repo"
    _create_multi_module_repo(repo_dir)

    overview = analyze_repository(str(repo_dir))
    assert overview.total_files == 4  # __init__.py, db.py, app.py, README.md (.env skipped)
    assert overview.language_counts[".py"] == 3
    assert overview.language_counts[".md"] == 1
    assert [m.file_path for m in overview.modules] == ["pkg/app.py", "pkg/db.py"]
    assert overview.modules[0].functions == ["run_app"]
    assert overview.modules[1].classes == ["Database"]
    assert overview.internal_edges[0].source == "pkg.app"
    assert overview.internal_edges[0].target == "pkg.db"
    assert "fastapi" in overview.external_deps
    assert overview.mermaid_architecture.startswith("flowchart LR")
    assert "pkg_app --> pkg_db" in overview.mermaid_architecture
    assert overview.mermaid_flowchart.startswith("flowchart TD")
    assert "pkg/app.py" in overview.mermaid_flowchart


def test_fetch_open_issues_filters_out_pull_requests() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/repos/acme/demo/issues"
        return httpx.Response(
            200,
            json=[
                {
                    "number": 10,
                    "title": "Fix bug",
                    "html_url": "https://github.com/acme/demo/pull/10",
                    "pull_request": {"url": "..."},
                },
                {
                    "number": 11,
                    "title": "Crash on startup",
                    "html_url": "https://github.com/acme/demo/issues/11",
                    "comments": 2,
                    "labels": [{"name": "bug"}],
                    "body": "Stacktrace details...",
                },
            ],
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    issues = fetch_open_issues("acme", "demo", client=client)
    assert len(issues) == 1
    assert issues[0].number == 11
    assert issues[0].labels == ["bug"]


def test_explore_endpoint_returns_diagrams_and_rejects_bad_url(tmp_path: Path) -> None:
    repo_dir = tmp_path / "api_demo"
    _create_multi_module_repo(repo_dir)

    cfg = Settings(_env_file=None, llm_provider="fake", embedding_provider="fake")
    app = create_app(settings=cfg, run_store=InMemoryRunStore())
    with TestClient(app) as client:
        ok = client.post("/repos/explore", json={"repo_url": str(repo_dir)})
        assert ok.status_code == 200
        body = ok.json()
        assert body["mermaid_architecture"].startswith("flowchart LR")
        assert body["mermaid_flowchart"].startswith("flowchart TD")
        assert len(body["modules"]) == 2

        bad = client.post("/repos/explore", json={"repo_url": "ext::sh -c id"})
        assert bad.status_code == 422
