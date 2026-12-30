"""HTTP and SSE client helpers for the RepoPilot Streamlit UI."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import httpx


class ApiClientError(RuntimeError):
    """Readable error raised when the RepoPilot FastAPI backend returns an error."""


@dataclass(frozen=True, slots=True)
class ParsedSSEEvent:
    """Decoded Server-Sent Event frame."""

    event: str
    data: dict[str, object]


def _auth_headers(api_key: str | None) -> dict[str, str]:
    if api_key and api_key.strip():
        return {"X-API-Key": api_key.strip()}
    return {}


def _raise_for_api_error(resp: httpx.Response) -> None:
    if resp.is_success:
        return
    try:
        payload = resp.json()
        detail = payload.get("detail")
        if isinstance(detail, list) and detail:
            msg = "; ".join(str(item.get("msg", item)) for item in detail if isinstance(item, dict))
        elif detail:
            msg = str(detail)
        else:
            msg = resp.text
    except Exception:
        msg = resp.text
    raise ApiClientError(f"HTTP {resp.status_code}: {msg}")


def iter_sse_events(lines: Iterable[str]) -> Iterator[ParsedSSEEvent]:
    """Parse raw SSE text lines into `ParsedSSEEvent` objects."""
    event_name = "message"
    data_lines: list[str] = []

    for raw_line in lines:
        line = raw_line.rstrip("\r\n")
        if line == "":
            if data_lines:
                payload_text = "\n".join(data_lines)
                try:
                    parsed = json.loads(payload_text)
                    data = parsed if isinstance(parsed, dict) else {"raw": parsed}
                except json.JSONDecodeError:
                    data = {"raw": payload_text}
                yield ParsedSSEEvent(event=event_name, data=data)
            event_name = "message"
            data_lines = []
            continue

        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event_name = line.split(":", 1)[1].strip() or "message"
        elif line.startswith("data:"):
            data_lines.append(line.split(":", 1)[1].lstrip())

    if data_lines:
        payload_text = "\n".join(data_lines)
        try:
            parsed = json.loads(payload_text)
            data = parsed if isinstance(parsed, dict) else {"raw": parsed}
        except json.JSONDecodeError:
            data = {"raw": payload_text}
        yield ParsedSSEEvent(event=event_name, data=data)


def explore_repository_api(
    api_base_url: str,
    repo_url: str,
    *,
    commit_sha: str | None = None,
    issue_limit: int = 20,
    api_key: str | None = None,
    client: httpx.Client | None = None,
) -> dict[str, object]:
    """Call `POST /repos/explore` to generate diagrams and fetch open issues."""
    base = api_base_url.rstrip("/")
    payload: dict[str, object] = {
        "repo_url": repo_url.strip(),
        "issue_limit": issue_limit,
    }
    if commit_sha and commit_sha.strip():
        payload["commit_sha"] = commit_sha.strip()

    http_client = client or httpx.Client(timeout=120.0)
    resp = http_client.post(f"{base}/repos/explore", json=payload, headers=_auth_headers(api_key))
    _raise_for_api_error(resp)
    return dict(resp.json())


def submit_issue_run(
    api_base_url: str,
    issue_url: str,
    *,
    commit_sha: str | None = None,
    max_retries: int = 3,
    api_key: str | None = None,
    client: httpx.Client | None = None,
) -> dict[str, object]:
    """Submit an issue investigation run to `POST /runs`."""
    base = api_base_url.rstrip("/")
    payload: dict[str, object] = {
        "issue_url": issue_url.strip(),
        "max_retries": max_retries,
    }
    if commit_sha and commit_sha.strip():
        payload["commit_sha"] = commit_sha.strip()

    http_client = client or httpx.Client(timeout=30.0)
    resp = http_client.post(f"{base}/runs", json=payload, headers=_auth_headers(api_key))
    _raise_for_api_error(resp)
    return dict(resp.json())


def fetch_run_detail(
    api_base_url: str,
    run_id: str,
    *,
    api_key: str | None = None,
    client: httpx.Client | None = None,
) -> dict[str, object]:
    """Fetch complete run details from `GET /runs/{run_id}`."""
    base = api_base_url.rstrip("/")
    http_client = client or httpx.Client(timeout=30.0)
    resp = http_client.get(f"{base}/runs/{run_id}", headers=_auth_headers(api_key))
    _raise_for_api_error(resp)
    return dict(resp.json())


def stream_run_events(
    api_base_url: str,
    run_id: str,
    *,
    api_key: str | None = None,
    client: httpx.Client | None = None,
) -> Iterator[ParsedSSEEvent]:
    """Stream SSE progress events from `GET /runs/{run_id}/stream`."""
    base = api_base_url.rstrip("/")
    http_client = client or httpx.Client(timeout=None)
    with http_client.stream(
        "GET",
        f"{base}/runs/{run_id}/stream",
        headers=_auth_headers(api_key),
    ) as resp:
        _raise_for_api_error(resp)
        yield from iter_sse_events(resp.iter_lines())
