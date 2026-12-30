"""Unit tests for the Phase 1 ingestion CLI."""

from __future__ import annotations

import subprocess
from pathlib import Path

from repopilot.ingestion.cli import main


def test_ingest_cli_dry_run_on_local_repo(tmp_path: Path, capsys: object) -> None:
    repo_dir = tmp_path / "cli_repo"
    repo_dir.mkdir()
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
    (repo_dir / "mod.py").write_text("def ping() -> str:\n    return 'pong'\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "init"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )

    exit_code = main([str(repo_dir), "--dry-run"])
    assert exit_code == 0
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    assert "chunks=1" in captured.out
