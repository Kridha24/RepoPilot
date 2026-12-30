"""Safe git cloning and commit checkout utilities."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

_GITHUB_HTTPS_RE = re.compile(r"^/([^/]+)/([^/]+?)(?:\.git)?/?$")
_GITHUB_SSH_RE = re.compile(r"^git@github\.com:([^/]+)/([^/]+?)(?:\.git)?$")
_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")


class GitError(RuntimeError):
    """Raised when a git URL is invalid or a git command fails."""


@dataclass(frozen=True, slots=True)
class GitRepoInfo:
    """Parsed repository identity and safe clone URL."""

    owner: str
    name: str
    clone_url: str
    is_local: bool = False


def parse_repo_url(repo_url: str) -> GitRepoInfo:
    """Parse a public GitHub URL or local git directory path.

    Rejects unsafe git transport schemes (such as `ext::` or `fd::`).
    """
    raw = repo_url.strip()
    if not raw:
        raise GitError("Repository URL must not be empty.")

    ssh_match = _GITHUB_SSH_RE.match(raw)
    if ssh_match:
        owner, name = ssh_match.group(1), ssh_match.group(2)
        return GitRepoInfo(
            owner=owner,
            name=name,
            clone_url=f"https://github.com/{owner}/{name}.git",
        )

    parsed = urlparse(raw)
    if parsed.scheme in {"https", "http"}:
        if parsed.hostname not in {"github.com", "www.github.com"}:
            raise GitError(f"Only GitHub HTTPS URLs are supported, got host: {parsed.hostname}")
        path_match = _GITHUB_HTTPS_RE.match(parsed.path)
        if not path_match:
            raise GitError(
                f"Expected GitHub repository URL 'https://github.com/<owner>/<repo>', got: {raw}"
            )
        owner, name = path_match.group(1), path_match.group(2)
        return GitRepoInfo(
            owner=owner,
            name=name,
            clone_url=f"https://github.com/{owner}/{name}.git",
        )

    if parsed.scheme == "" and not raw.startswith("-"):
        local_path = Path(raw).expanduser().resolve()
        if local_path.exists() and local_path.is_dir():
            return GitRepoInfo(
                owner="local",
                name=local_path.name,
                clone_url=str(local_path),
                is_local=True,
            )

    raise GitError(f"Unsupported or invalid repository URL: {repo_url}")


def _run_git(args: list[str], *, cwd: Path | None = None, timeout: float = 120.0) -> str:
    cmd = ["git", "-c", "core.hooksPath=/dev/null", "-c", "core.symlinks=false", *args]
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise GitError(f"Git command timed out: {' '.join(cmd)}") from exc
    except OSError as exc:
        raise GitError(f"Failed to run git: {exc}") from exc

    if proc.returncode != 0:
        stderr = proc.stderr.strip() or proc.stdout.strip()
        raise GitError(f"Git command failed ({proc.returncode}): {stderr}")
    return proc.stdout.strip()


def clone_and_checkout(
    repo_info: GitRepoInfo,
    target_dir: Path,
    *,
    commit_sha: str | None = None,
) -> str:
    """Clone a repository safely into `target_dir` and return the resolved commit SHA."""
    if commit_sha is not None and not _SHA_RE.match(commit_sha):
        raise GitError(f"Invalid commit SHA format: {commit_sha}")

    target_dir.parent.mkdir(parents=True, exist_ok=True)

    clone_source = repo_info.clone_url
    if repo_info.is_local:
        clone_source = Path(repo_info.clone_url).as_uri()

    if commit_sha is None:
        _run_git(["clone", "--depth", "1", "--no-tags", "--", clone_source, str(target_dir)])
    else:
        _run_git(["clone", "--no-checkout", "--no-tags", "--", clone_source, str(target_dir)])
        try:
            _run_git(["checkout", "--detach", commit_sha], cwd=target_dir)
        except GitError:
            _run_git(["fetch", "--depth", "1", "origin", commit_sha], cwd=target_dir)
            _run_git(["checkout", "--detach", commit_sha], cwd=target_dir)

    return _run_git(["rev-parse", "HEAD"], cwd=target_dir)
