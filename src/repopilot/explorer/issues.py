"""Fetch open public GitHub issues for a repository."""

from __future__ import annotations

from dataclasses import dataclass, field

import httpx

from repopilot.retrieval.github_issue import IssueFetchError, _github_headers


@dataclass(frozen=True, slots=True)
class OpenIssueSummary:
    """Summary of an open GitHub issue (treated as untrusted data)."""

    number: int
    title: str
    url: str
    comments: int = 0
    labels: list[str] = field(default_factory=list)
    body_preview: str = ""


def fetch_open_issues(
    owner: str,
    repo: str,
    *,
    limit: int = 20,
    github_token: str = "",
    client: httpx.Client | None = None,
    timeout_seconds: float = 30.0,
) -> list[OpenIssueSummary]:
    """Fetch open issues (excluding pull requests) for `<owner>/<repo>`."""
    if owner == "local":
        return []

    http_client = client or httpx.Client(timeout=timeout_seconds)
    per_page = max(1, min(limit * 2, 100))
    api_url = f"https://api.github.com/repos/{owner}/{repo}/issues"
    try:
        resp = http_client.get(
            api_url,
            params={"state": "open", "per_page": per_page},
            headers=_github_headers(github_token),
        )
        resp.raise_for_status()
    except httpx.HTTPError as exc:
        raise IssueFetchError(f"Failed to fetch open issues for {owner}/{repo}: {exc}") from exc

    issues: list[OpenIssueSummary] = []
    for item in resp.json():
        if "pull_request" in item:
            continue
        body = str(item.get("body") or "").strip()
        preview = body[:240] + ("..." if len(body) > 240 else "")
        labels = [
            str(lbl.get("name", ""))
            for lbl in (item.get("labels") or [])
            if isinstance(lbl, dict) and lbl.get("name")
        ]
        issues.append(
            OpenIssueSummary(
                number=int(item["number"]),
                title=str(item.get("title") or ""),
                url=str(
                    item.get("html_url")
                    or f"https://github.com/{owner}/{repo}/issues/{item['number']}"
                ),
                comments=int(item.get("comments") or 0),
                labels=labels,
                body_preview=preview,
            )
        )
        if len(issues) >= limit:
            break
    return issues
