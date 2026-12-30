"""GitHub issue URL parser and REST API fetcher."""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx

_ISSUE_PATH_RE = re.compile(r"^/([^/]+)/([^/]+)/issues/(\d+)/?$")


class IssueFetchError(RuntimeError):
    """Raised when a GitHub issue URL is invalid or fetching fails."""


@dataclass(frozen=True, slots=True)
class GitHubIssue:
    """Public GitHub issue metadata (treated as untrusted data)."""

    owner: str
    repo: str
    number: int
    url: str
    title: str
    body: str

    @property
    def repo_url(self) -> str:
        """Canonical HTTPS URL for the parent repository."""
        return f"https://github.com/{self.owner}/{self.repo}"

    def query_text(self) -> str:
        """Combine title and body for retrieval queries."""
        parts = [self.title.strip()]
        if self.body.strip():
            parts.append(self.body.strip())
        return "\n\n".join(parts)


@dataclass(frozen=True, slots=True)
class ParsedIssueRef:
    """Parsed owner, repository, and issue number from a GitHub issue URL."""

    owner: str
    repo: str
    number: int
    url: str


def parse_issue_url(issue_url: str) -> ParsedIssueRef:
    """Parse `https://github.com/<owner>/<repo>/issues/<number>`."""
    raw = issue_url.strip()
    parsed = urlparse(raw)
    if parsed.scheme not in {"https", "http"} or parsed.hostname not in {
        "github.com",
        "www.github.com",
    }:
        raise IssueFetchError(f"Expected a github.com issue URL, got: {issue_url}")

    match = _ISSUE_PATH_RE.match(parsed.path)
    if not match:
        raise IssueFetchError(
            "Expected URL format 'https://github.com/<owner>/<repo>/issues/<number>', "
            f"got: {issue_url}"
        )

    owner, repo, num_str = match.group(1), match.group(2), match.group(3)
    return ParsedIssueRef(
        owner=owner,
        repo=repo,
        number=int(num_str),
        url=f"https://github.com/{owner}/{repo}/issues/{num_str}",
    )


def _github_headers(token: str) -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "RepoPilot/0.1",
    }
    if token.strip():
        headers["Authorization"] = f"Bearer {token.strip()}"
    return headers


def fetch_github_issue(
    issue_url: str,
    *,
    github_token: str = "",
    client: httpx.Client | None = None,
    timeout_seconds: float = 30.0,
) -> GitHubIssue:
    """Fetch a public GitHub issue's title and body without PR text."""
    ref = parse_issue_url(issue_url)
    api_url = f"https://api.github.com/repos/{ref.owner}/{ref.repo}/issues/{ref.number}"
    http_client = client or httpx.Client(timeout=timeout_seconds)

    try:
        resp = http_client.get(api_url, headers=_github_headers(github_token))
        resp.raise_for_status()
    except httpx.HTTPError as exc:
        raise IssueFetchError(f"Failed to fetch GitHub issue {ref.url}: {exc}") from exc

    data = resp.json()
    if "pull_request" in data:
        raise IssueFetchError(f"URL {ref.url} is a pull request, not an issue.")

    return GitHubIssue(
        owner=ref.owner,
        repo=ref.repo,
        number=ref.number,
        url=ref.url,
        title=str(data.get("title") or ""),
        body=str(data.get("body") or ""),
    )


def fetch_default_branch_sha(
    owner: str,
    repo: str,
    *,
    github_token: str = "",
    client: httpx.Client | None = None,
    timeout_seconds: float = 30.0,
) -> str:
    """Fetch the HEAD commit SHA of a GitHub repository's default branch."""
    http_client = client or httpx.Client(timeout=timeout_seconds)
    headers = _github_headers(github_token)

    try:
        repo_resp = http_client.get(
            f"https://api.github.com/repos/{owner}/{repo}",
            headers=headers,
        )
        repo_resp.raise_for_status()
        default_branch = str(repo_resp.json().get("default_branch") or "main")

        commit_resp = http_client.get(
            f"https://api.github.com/repos/{owner}/{repo}/commits/{default_branch}",
            headers=headers,
        )
        commit_resp.raise_for_status()
    except httpx.HTTPError as exc:
        raise IssueFetchError(
            f"Failed to resolve default branch HEAD for {owner}/{repo}: {exc}"
        ) from exc

    sha = str(commit_resp.json().get("sha") or "")
    if not sha:
        raise IssueFetchError(f"Empty HEAD SHA returned for {owner}/{repo}@{default_branch}.")
    return sha
