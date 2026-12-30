"""Collect closed GitHub issues paired with merged PRs and pre-fix commits."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import httpx

from repopilot.evaluation.dataset import EvalCase
from repopilot.ingestion.filters import is_in_ignored_dir, is_secret_path

_CLOSES_ISSUE_RE = re.compile(
    r"\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?)\s+#(\d+)\b",
    re.IGNORECASE,
)


class CollectorError(RuntimeError):
    """Raised when collecting evaluation cases fails."""


def extract_linked_issue_numbers(text: str) -> list[int]:
    """Extract issue numbers referenced with closing keywords (e.g. `Fixes #123`)."""
    seen: set[int] = set()
    numbers: list[int] = []
    for match in _CLOSES_ISSUE_RE.finditer(text or ""):
        num = int(match.group(1))
        if num not in seen:
            seen.add(num)
            numbers.append(num)
    return numbers


def _github_headers(token: str) -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "RepoPilot-Eval/0.1",
    }
    if token.strip():
        headers["Authorization"] = f"Bearer {token.strip()}"
    return headers


def _git(repo_dir: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-c", "core.hooksPath=/dev/null", "-c", "core.symlinks=false", *args],
        cwd=repo_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise CollectorError(proc.stderr.strip() or proc.stdout.strip())
    return proc.stdout.strip()


def _changed_python_files_at_base(
    repo_dir: Path,
    base_sha: str,
    merge_sha: str,
) -> list[str]:
    """Inspect git diff locally to find existing `.py` files modified/deleted/renamed by PR."""
    diff_out = _git(
        repo_dir,
        "diff-tree",
        "--no-commit-id",
        "--name-status",
        "-M",
        "-r",
        base_sha,
        merge_sha,
    )
    gold_files: list[str] = []
    seen: set[str] = set()
    for line in diff_out.splitlines():
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        status = parts[0]
        if status.startswith("A"):
            # Newly added files did not exist at base_commit_sha
            continue
        rel_path_str = parts[1] if status.startswith("R") else parts[-1]
        rel_path = Path(rel_path_str)
        if rel_path.suffix.lower() != ".py":
            continue
        if is_in_ignored_dir(rel_path) or is_secret_path(rel_path):
            continue
        # Verify the file actually exists in the pre-fix tree
        check = subprocess.run(
            ["git", "cat-file", "-e", f"{base_sha}:{rel_path_str}"],
            cwd=repo_dir,
            capture_output=True,
            check=False,
        )
        if check.returncode == 0 and rel_path_str not in seen:
            seen.add(rel_path_str)
            gold_files.append(rel_path_str)

    return sorted(gold_files)


def _resolve_base_commit(repo_dir: Path, merge_sha: str) -> str | None:
    """Return `merge_sha^1` (the commit immediately before the merged PR), or None."""
    try:
        return _git(repo_dir, "rev-parse", f"{merge_sha}^1")
    except CollectorError:
        return None


def collect_eval_cases_from_repo(
    owner: str,
    repo: str,
    *,
    target_count: int = 15,
    github_token: str = "",
    client: httpx.Client | None = None,
    repo_dir: Path | None = None,
    max_pr_pages: int = 4,
) -> list[EvalCase]:
    """Collect closed issues paired with merged PRs and their pre-fix base commit.

    Uses GitHub REST API for PR/issue metadata and local git history for exact
    pre-fix parent commits and changed `.py` files (never exposing PR text in output).
    """
    http_client = client or httpx.Client(timeout=30.0)
    headers = _github_headers(github_token)

    tmp_dir: Path | None = None
    if repo_dir is None:
        tmp_dir = Path(tempfile.mkdtemp(prefix=f"repopilot_collect_{owner}_{repo}_"))
        local_repo = tmp_dir / repo
        subprocess.run(
            [
                "git",
                "-c",
                "core.hooksPath=/dev/null",
                "-c",
                "core.symlinks=false",
                "clone",
                "--filter=blob:none",
                "--no-tags",
                f"https://github.com/{owner}/{repo}.git",
                str(local_repo),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    else:
        local_repo = repo_dir

    cases: list[EvalCase] = []
    seen_issues: set[int] = set()

    try:
        for page in range(1, max_pr_pages + 1):
            if len(cases) >= target_count:
                break
            resp = http_client.get(
                f"https://api.github.com/repos/{owner}/{repo}/pulls",
                params={
                    "state": "closed",
                    "sort": "updated",
                    "direction": "desc",
                    "per_page": 100,
                    "page": page,
                },
                headers=headers,
            )
            resp.raise_for_status()
            prs = resp.json()
            if not prs:
                break

            for pr in prs:
                if len(cases) >= target_count:
                    break
                if not pr.get("merged_at"):
                    continue
                merge_sha = pr.get("merge_commit_sha")
                if not merge_sha:
                    continue

                linked = extract_linked_issue_numbers(
                    f"{pr.get('title') or ''}\n{pr.get('body') or ''}"
                )
                if len(linked) != 1:
                    continue
                issue_num = linked[0]
                if issue_num in seen_issues:
                    continue

                base_sha = _resolve_base_commit(local_repo, str(merge_sha))
                if base_sha is None:
                    continue

                gold_files = _changed_python_files_at_base(local_repo, base_sha, str(merge_sha))
                if not gold_files:
                    continue

                issue_resp = http_client.get(
                    f"https://api.github.com/repos/{owner}/{repo}/issues/{issue_num}",
                    headers=headers,
                )
                if issue_resp.status_code != 200:
                    continue
                issue_data = issue_resp.json()
                if "pull_request" in issue_data or issue_data.get("state") != "closed":
                    continue
                title = str(issue_data.get("title") or "").strip()
                body = str(issue_data.get("body") or "").strip()
                if not title:
                    continue

                seen_issues.add(issue_num)
                cases.append(
                    EvalCase(
                        repo_owner=owner,
                        repo_name=repo,
                        issue_number=issue_num,
                        issue_title=title,
                        issue_body=body,
                        pr_number=int(pr["number"]),
                        base_commit_sha=base_sha,
                        gold_files=gold_files,
                    )
                )
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return cases
