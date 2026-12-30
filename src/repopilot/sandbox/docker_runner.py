"""Isolated Docker test runner (non-root, no network, no host mounts, resource caps)."""

from __future__ import annotations

import io
import shutil
import subprocess
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from repopilot.ingestion.filters import is_in_ignored_dir, is_secret_path


@dataclass(frozen=True, slots=True)
class SandboxConfig:
    """Resource and isolation limits for running untrusted repository tests."""

    image: str = "repopilot-sandbox:latest"
    cpus: float = 1.0
    memory_mb: int = 512
    pids_limit: int = 128
    timeout_seconds: int = 60
    user_id: str = "10001:10001"
    test_command: tuple[str, ...] = ("pytest", "-q")


@dataclass(frozen=True, slots=True)
class SandboxResult:
    """Result returned after attempting to run tests in an isolated sandbox."""

    executed: bool
    passed: bool
    exit_code: int
    stdout: str
    stderr: str
    duration_ms: float
    error: str | None = None

    @property
    def combined_output(self) -> str:
        """Formatted stdout + stderr + error for logs and UI."""
        parts: list[str] = []
        if self.stdout.strip():
            parts.append(self.stdout.strip())
        if self.stderr.strip():
            parts.append(self.stderr.strip())
        if self.error:
            parts.append(f"Sandbox error: {self.error}")
        return "\n".join(parts)


class SandboxRunner(Protocol):
    """Protocol for running tests inside an isolated environment."""

    def run_tests(
        self,
        repo_dir: Path,
        *,
        test_paths: list[str] | None = None,
        run_full_suite: bool = True,
    ) -> SandboxResult:
        """Execute repository tests on a copy of `repo_dir` and return real output."""
        ...


def build_repo_tar_bytes(repo_dir: Path) -> bytes:
    """Package `repo_dir` into an in-memory tar archive, skipping `.git` and secrets."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for path in sorted(repo_dir.rglob("*")):
            if path.is_symlink():
                continue
            rel = path.relative_to(repo_dir)
            if is_in_ignored_dir(rel) or rel.parts[0] == ".git":
                continue
            if path.is_file() and is_secret_path(rel):
                continue
            if path.is_file():
                info = tf.gettarinfo(path, arcname=rel.as_posix())
                info.uid = 10001
                info.gid = 10001
                info.uname = "sandbox"
                info.gname = "sandbox"
                with path.open("rb") as fh:
                    tf.addfile(info, fh)
    return buf.getvalue()


def build_docker_command(
    config: SandboxConfig,
    *,
    test_paths: list[str] | None = None,
    run_full_suite: bool = True,
) -> list[str]:
    """Construct a hardened `docker run` command with zero host mounts or network."""
    base_cmd = list(config.test_command)
    safe_paths = [
        p for p in (test_paths or []) if not p.startswith("-") and ".." not in Path(p).parts
    ]

    if safe_paths and run_full_suite:
        targeted = " ".join(subprocess.list2cmdline([arg]) for arg in [*base_cmd, *safe_paths])
        full = " ".join(subprocess.list2cmdline([arg]) for arg in base_cmd)
        test_step = (
            f"timeout {int(config.timeout_seconds)}s {targeted} && "
            f"timeout {int(config.timeout_seconds)}s {full}"
        )
    elif safe_paths:
        targeted = " ".join(subprocess.list2cmdline([arg]) for arg in [*base_cmd, *safe_paths])
        test_step = f"timeout {int(config.timeout_seconds)}s {targeted}"
    else:
        full = " ".join(subprocess.list2cmdline([arg]) for arg in base_cmd)
        test_step = f"timeout {int(config.timeout_seconds)}s {full}"

    shell_script = f"mkdir -p /tmp/repo && tar -xf - -C /tmp/repo && cd /tmp/repo && {test_step}"

    return [
        "docker",
        "run",
        "--rm",
        "-i",
        "--network=none",
        f"--user={config.user_id}",
        "--read-only",
        "--tmpfs=/tmp:rw,nosuid,size=256m",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        f"--cpus={config.cpus}",
        f"--memory={config.memory_mb}m",
        f"--memory-swap={config.memory_mb}m",
        f"--pids-limit={config.pids_limit}",
        "--env=HOME=/tmp",
        "--env=PYTHONDONTWRITEBYTECODE=1",
        "--env=PYTHONPATH=/tmp/repo:/tmp/repo/src",
        "--entrypoint=sh",
        config.image,
        "-c",
        shell_script,
    ]


def check_docker_worker_ready(
    *,
    image: str = "repopilot-sandbox:latest",
    timeout_seconds: float = 3.0,
) -> tuple[bool, str]:
    """Verify Docker CLI, daemon reachability, and sandbox image availability."""
    if shutil.which("docker") is None:
        return False, "docker_cli_missing"

    try:
        info = subprocess.run(
            ["docker", "info"],
            capture_output=True,
            timeout=timeout_seconds,
            check=False,
        )
        if info.returncode != 0:
            return False, "docker_daemon_unreachable"

        img = subprocess.run(
            ["docker", "image", "inspect", image],
            capture_output=True,
            timeout=timeout_seconds,
            check=False,
        )
        if img.returncode != 0:
            return False, f"sandbox_image_missing:{image}"
    except (subprocess.TimeoutExpired, OSError):
        return False, "docker_check_failed"

    return True, "ok"


class DockerSandboxRunner:
    """Runs repository tests strictly inside an isolated Docker container."""

    def __init__(self, config: SandboxConfig | None = None) -> None:
        self.config = config or SandboxConfig()

    def run_tests(
        self,
        repo_dir: Path,
        *,
        test_paths: list[str] | None = None,
        run_full_suite: bool = True,
    ) -> SandboxResult:
        started = time.perf_counter()
        if shutil.which("docker") is None:
            return SandboxResult(
                executed=False,
                passed=False,
                exit_code=-1,
                stdout="",
                stderr="",
                duration_ms=(time.perf_counter() - started) * 1000.0,
                error="Docker binary not found; refusing to run untrusted repo code on host.",
            )

        tar_payload = build_repo_tar_bytes(repo_dir)
        cmd = build_docker_command(
            self.config,
            test_paths=test_paths,
            run_full_suite=run_full_suite,
        )

        try:
            proc = subprocess.run(
                cmd,
                input=tar_payload,
                capture_output=True,
                timeout=self.config.timeout_seconds + 15,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            elapsed = (time.perf_counter() - started) * 1000.0
            return SandboxResult(
                executed=True,
                passed=False,
                exit_code=124,
                stdout=(exc.stdout or b"").decode("utf-8", errors="replace"),
                stderr=(exc.stderr or b"").decode("utf-8", errors="replace"),
                duration_ms=elapsed,
                error=f"Sandbox timed out after {self.config.timeout_seconds}s.",
            )
        except OSError as exc:
            elapsed = (time.perf_counter() - started) * 1000.0
            return SandboxResult(
                executed=False,
                passed=False,
                exit_code=-1,
                stdout="",
                stderr="",
                duration_ms=elapsed,
                error=f"Failed to launch Docker sandbox: {exc}",
            )

        elapsed = (time.perf_counter() - started) * 1000.0
        stdout = proc.stdout.decode("utf-8", errors="replace")
        stderr = proc.stderr.decode("utf-8", errors="replace")
        err_msg = (
            "No tests were collected inside sandbox (pytest exit code 5)."
            if proc.returncode == 5
            else None
        )
        return SandboxResult(
            executed=True,
            passed=proc.returncode == 0,
            exit_code=proc.returncode,
            stdout=stdout,
            stderr=stderr,
            duration_ms=elapsed,
            error=err_msg,
        )


class FakeSandboxRunner:
    """Deterministic test double for `SandboxRunner` in offline unit tests."""

    def __init__(self, results: list[SandboxResult] | None = None) -> None:
        self._results = list(
            results
            or [
                SandboxResult(
                    executed=True,
                    passed=True,
                    exit_code=0,
                    stdout="1 passed in 0.05s",
                    stderr="",
                    duration_ms=50.0,
                )
            ]
        )
        self.calls: list[tuple[Path, list[str] | None]] = []

    def run_tests(
        self,
        repo_dir: Path,
        *,
        test_paths: list[str] | None = None,
        run_full_suite: bool = True,
    ) -> SandboxResult:
        del run_full_suite
        self.calls.append((repo_dir, test_paths))
        idx = min(len(self.calls) - 1, len(self._results) - 1)
        return self._results[idx]
