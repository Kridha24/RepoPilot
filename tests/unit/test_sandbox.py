"""Unit tests for the Docker sandbox runner and safe patch applier."""

from __future__ import annotations

import io
import subprocess
import tarfile
from pathlib import Path

import pytest

from repopilot.sandbox.docker_runner import (
    DockerSandboxRunner,
    SandboxConfig,
    build_docker_command,
    build_repo_tar_bytes,
)
from repopilot.sandbox.patch_applier import (
    FileEdit,
    NewFileSpec,
    PatchApplyError,
    PatchProposal,
    apply_patch_proposal,
)


def test_build_repo_tar_skips_git_and_secrets(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / ".git" / "config").write_text("secret", encoding="utf-8")
    (repo / ".env").write_text("API_KEY=123", encoding="utf-8")
    (repo / "app.py").write_text("def x(): return 1\n", encoding="utf-8")

    raw_tar = build_repo_tar_bytes(repo)
    with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r") as tf:
        names = tf.getnames()
        members = tf.getmembers()

    assert names == ["app.py"]
    assert members[0].uid == 10001
    assert members[0].gid == 10001


def test_build_docker_command_enforces_hard_isolation() -> None:
    cmd = build_docker_command(SandboxConfig(), test_paths=["tests/test_fix.py"])
    joined = " ".join(cmd)
    assert "--network=none" in cmd
    assert "--user=10001:10001" in cmd
    assert "--read-only" in cmd
    assert "--cap-drop=ALL" in cmd
    assert "--security-opt=no-new-privileges" in cmd
    assert "--cpus=1.0" in cmd
    assert "--memory=512m" in cmd
    assert "--pids-limit=128" in cmd
    assert "-v" not in cmd
    assert "--volume" not in cmd
    assert "docker.sock" not in joined
    assert "tests/test_fix.py" in joined


def test_docker_sandbox_refuses_host_execution_when_docker_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "test_x.py").write_text("def test_ok(): assert True\n", encoding="utf-8")
    monkeypatch.setattr("shutil.which", lambda _name: None)

    runner = DockerSandboxRunner()
    res = runner.run_tests(tmp_path)
    assert res.executed is False
    assert res.passed is False
    assert res.error is not None
    assert "Docker binary not found" in res.error


def test_docker_sandbox_runs_with_mocked_docker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "test_x.py").write_text("def test_ok(): assert True\n", encoding="utf-8")
    monkeypatch.setattr("shutil.which", lambda _name: "/usr/local/bin/docker")

    def fake_run(*args, **kwargs):
        del args, kwargs
        return subprocess.CompletedProcess(
            args=["docker"],
            returncode=0,
            stdout=b"1 passed in 0.02s\n",
            stderr=b"",
        )

    monkeypatch.setattr("subprocess.run", fake_run)
    res = DockerSandboxRunner().run_tests(tmp_path)
    assert res.executed is True
    assert res.passed is True
    assert "1 passed" in res.combined_output


def test_apply_patch_proposal_and_security_guards(tmp_path: Path) -> None:
    src = tmp_path / "src_repo"
    src.mkdir()
    (src / "calc.py").write_text("def div(a: int, b: int) -> float:\n    return a / b\n")
    (src / ".env").write_text("SECRET=abc\n")

    ws = tmp_path / "workspace"
    result = apply_patch_proposal(
        src,
        ws,
        PatchProposal(
            edits=[
                FileEdit(
                    file_path="calc.py",
                    search="    return a / b",
                    replace="    if b == 0:\n        raise ValueError('zero')\n    return a / b",
                )
            ],
            test_files=[
                NewFileSpec(
                    file_path="tests/test_calc.py",
                    content="import pytest\nfrom calc import div\n\n"
                    "def test_zero():\n    with pytest.raises(ValueError):\n        div(1, 0)\n",
                )
            ],
        ),
    )
    assert result.modified_files == ["calc.py", "tests/test_calc.py"]
    assert "raise ValueError('zero')" in result.unified_diff
    assert not (ws / ".env").exists()

    # Path traversal blocked
    with pytest.raises(PatchApplyError, match="Unsafe path"):
        apply_patch_proposal(
            src,
            tmp_path / "ws_bad",
            PatchProposal(edits=[FileEdit(file_path="../escape.py", search="a", replace="b")]),
        )

    # Secret path blocked
    with pytest.raises(PatchApplyError, match="secret"):
        apply_patch_proposal(
            src,
            tmp_path / "ws_secret",
            PatchProposal(edits=[FileEdit(file_path=".env", search="a", replace="b")]),
        )

    # Missing snippet fails cleanly
    with pytest.raises(PatchApplyError, match="not found"):
        apply_patch_proposal(
            src,
            tmp_path / "ws_missing",
            PatchProposal(edits=[FileEdit(file_path="calc.py", search="nope", replace="x")]),
        )
