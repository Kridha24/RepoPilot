"""Unit tests for GitHub issue URL parsing and fetching."""

from __future__ import annotations

import httpx
import pytest

from repopilot.retrieval.github_issue import (
    IssueFetchError,
    fetch_default_branch_sha,
    fetch_github_issue,
    parse_issue_url,
)


def test_parse_issue_url_accepts_valid_and_rejects_pr_or_other_hosts() -> None:
    ref = parse_issue_url("https://github.com/pallets/flask/issues/1234/")
    assert ref.owner == "pallets"
    assert ref.repo == "flask"
    assert ref.number == 1234
    assert ref.url == "https://github.com/pallets/flask/issues/1234"

    with pytest.raises(IssueFetchError):
        parse_issue_url("https://github.com/pallets/flask/pull/1234")

    with pytest.raises(IssueFetchError):
        parse_issue_url("https://gitlab.com/org/repo/issues/1")


def test_fetch_github_issue_and_default_branch_sha_with_mock_transport() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/repos/octocat/demo/issues/7":
            return httpx.Response(
                200,
                json={
                    "title": "Crash in parse_config",
                    "body": "Raises ValueError when port is empty.",
                },
            )
        if request.url.path == "/repos/octocat/demo/issues/8":
            return httpx.Response(
                200,
                json={
                    "title": "Fix parse_config",
                    "pull_request": {"url": "https://api.github.com/repos/octocat/demo/pulls/8"},
                },
            )
        if request.url.path == "/repos/octocat/demo":
            return httpx.Response(200, json={"default_branch": "main"})
        if request.url.path == "/repos/octocat/demo/commits/main":
            return httpx.Response(200, json={"sha": "abc123def456"})
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    issue = fetch_github_issue("https://github.com/octocat/demo/issues/7", client=client)
    assert issue.title == "Crash in parse_config"
    assert "ValueError" in issue.query_text()
    assert issue.repo_url == "https://github.com/octocat/demo"

    with pytest.raises(IssueFetchError, match="pull request"):
        fetch_github_issue("https://github.com/octocat/demo/issues/8", client=client)

    sha = fetch_default_branch_sha("octocat", "demo", client=client)
    assert sha == "abc123def456"
