"""HTTP and SSE client helpers for the RepoPilot Streamlit developer platform."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass

import httpx


class ApiClientError(RuntimeError):
    """Readable error raised when the RepoPilot FastAPI backend fails or is unreachable."""


@dataclass(frozen=True, slots=True)
class ParsedSSEEvent:
    """Decoded Server-Sent Event frame."""

    event: str
    data: dict[str, object]


def _auth_headers(api_key: str | None) -> dict[str, str]:
    if api_key and api_key.strip():
        return {"X-API-Key": api_key.strip()}
    return {}


def _raise_for_api_error(resp: httpx.Response, *, endpoint: str = "") -> None:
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

    if resp.status_code == 401:
        msg = f"{msg} Check your API Key in Settings."
    elif resp.status_code == 404 and endpoint in {"/repos/explore", "/repositories"}:
        msg = (
            f"{msg} (Endpoint not found on the running FastAPI server. "
            "Restart `repopilot-api` so the latest routes are registered.)"
        )
    elif resp.status_code == 429:
        retry = resp.headers.get("retry-after", "")
        suffix = f" Retry after {retry}s." if retry else ""
        msg = f"{msg}{suffix}"
    raise ApiClientError(f"HTTP {resp.status_code}: {msg}")


@contextmanager
def _client_ctx(client: httpx.Client | None, *, timeout: float | None = 30.0):
    ctx = nullcontext(client) if client is not None else httpx.Client(timeout=timeout)
    try:
        with ctx as http_client:
            yield http_client
    except httpx.ConnectError as exc:
        raise ApiClientError(
            "Unable to reach the RepoPilot API server. Verify FastAPI Base URL in Settings "
            "and confirm `repopilot-api` is running."
        ) from exc
    except httpx.TimeoutException as exc:
        raise ApiClientError(
            "Request to RepoPilot API timed out. Check network connectivity or repository size."
        ) from exc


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


def check_api_health(
    api_base_url: str,
    *,
    client: httpx.Client | None = None,
) -> dict[str, object]:
    """Check `GET /health` liveness."""
    base = api_base_url.rstrip("/")
    with _client_ctx(client, timeout=5.0) as http_client:
        resp = http_client.get(f"{base}/health")
        _raise_for_api_error(resp)
        return dict(resp.json())


def check_api_readiness(
    api_base_url: str,
    *,
    client: httpx.Client | None = None,
) -> tuple[int, dict[str, object]]:
    """Inspect `GET /health/ready` returning `(status_code, payload)` honestly (200 or 503)."""
    base = api_base_url.rstrip("/")
    with _client_ctx(client, timeout=5.0) as http_client:
        resp = http_client.get(f"{base}/health/ready")
        try:
            data = dict(resp.json())
        except Exception:
            data = {"status": "unknown", "detail": resp.text}
        return resp.status_code, data


def explore_repository_api(
    api_base_url: str,
    repo_url: str,
    *,
    commit_sha: str | None = None,
    issue_limit: int = 20,
    api_key: str | None = None,
    client: httpx.Client | None = None,
) -> dict[str, object]:
    """Call `POST /repos/explore` to generate AST overview and fetch open issues."""
    base = api_base_url.rstrip("/")
    payload: dict[str, object] = {
        "repo_url": repo_url.strip(),
        "issue_limit": issue_limit,
    }
    if commit_sha and commit_sha.strip():
        payload["commit_sha"] = commit_sha.strip()

    with _client_ctx(client, timeout=120.0) as http_client:
        resp = http_client.post(
            f"{base}/repos/explore",
            json=payload,
            headers=_auth_headers(api_key),
        )
        _raise_for_api_error(resp, endpoint="/repos/explore")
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

    with _client_ctx(client, timeout=30.0) as http_client:
        resp = http_client.post(f"{base}/runs", json=payload, headers=_auth_headers(api_key))
        _raise_for_api_error(resp, endpoint="/runs")
        return dict(resp.json())


def list_runs_api(
    api_base_url: str,
    *,
    limit: int = 20,
    api_key: str | None = None,
    client: httpx.Client | None = None,
) -> list[dict[str, object]]:
    """Fetch recent runs from `GET /runs`."""
    base = api_base_url.rstrip("/")
    with _client_ctx(client, timeout=30.0) as http_client:
        resp = http_client.get(
            f"{base}/runs",
            params={"limit": limit},
            headers=_auth_headers(api_key),
        )
        _raise_for_api_error(resp)
        return list(resp.json())


def fetch_run_detail(
    api_base_url: str,
    run_id: str,
    *,
    api_key: str | None = None,
    client: httpx.Client | None = None,
) -> dict[str, object]:
    """Fetch complete run details from `GET /runs/{run_id}`."""
    base = api_base_url.rstrip("/")
    with _client_ctx(client, timeout=30.0) as http_client:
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
    with (
        _client_ctx(client, timeout=None) as http_client,
        http_client.stream(
            "GET",
            f"{base}/runs/{run_id}/stream",
            headers=_auth_headers(api_key),
        ) as resp,
    ):
        _raise_for_api_error(resp)
        yield from iter_sse_events(resp.iter_lines())


def index_repository_api(
    api_base_url: str,
    repo_url: str,
    *,
    commit_sha: str | None = None,
    force_reindex: bool = False,
    api_key: str | None = None,
    client: httpx.Client | None = None,
) -> dict[str, object]:
    """Enqueue full repository indexing via `POST /repositories/index`."""
    base = api_base_url.rstrip("/")
    payload: dict[str, object] = {
        "repo_url": repo_url.strip(),
        "force_reindex": force_reindex,
    }
    if commit_sha and commit_sha.strip():
        payload["commit_sha"] = commit_sha.strip()

    with _client_ctx(client, timeout=60.0) as http_client:
        resp = http_client.post(
            f"{base}/repositories/index",
            json=payload,
            headers=_auth_headers(api_key),
        )
        _raise_for_api_error(resp, endpoint="/repositories")
        return dict(resp.json())


def get_repository_status_api(
    api_base_url: str,
    repo_id: str,
    *,
    api_key: str | None = None,
    client: httpx.Client | None = None,
) -> dict[str, object]:
    """Fetch repository indexing status via `GET /repositories/{repo_id}/status`."""
    base = api_base_url.rstrip("/")
    with _client_ctx(client, timeout=30.0) as http_client:
        resp = http_client.get(
            f"{base}/repositories/{repo_id}/status",
            headers=_auth_headers(api_key),
        )
        _raise_for_api_error(resp, endpoint="/repositories")
        return dict(resp.json())


def list_repository_files_api(
    api_base_url: str,
    repo_id: str,
    *,
    api_key: str | None = None,
    client: httpx.Client | None = None,
) -> dict[str, object]:
    """Fetch indexed file catalog via `GET /repositories/{repo_id}/files`."""
    base = api_base_url.rstrip("/")
    with _client_ctx(client, timeout=30.0) as http_client:
        resp = http_client.get(
            f"{base}/repositories/{repo_id}/files",
            headers=_auth_headers(api_key),
        )
        _raise_for_api_error(resp, endpoint="/repositories")
        return dict(resp.json())


def fetch_indexed_file_content_api(
    api_base_url: str,
    repo_id: str,
    file_path: str,
    *,
    api_key: str | None = None,
    client: httpx.Client | None = None,
) -> dict[str, object]:
    """Fetch stored source code preview for an indexed file."""
    base = api_base_url.rstrip("/")
    with _client_ctx(client, timeout=30.0) as http_client:
        resp = http_client.get(
            f"{base}/repositories/{repo_id}/file",
            params={"path": file_path},
            headers=_auth_headers(api_key),
        )
        _raise_for_api_error(resp, endpoint="/repositories")
        return dict(resp.json())


def chat_repository_api(
    api_base_url: str,
    repo_id: str,
    question: str,
    *,
    conversation_id: str | None = None,
    mode: str = "hybrid",
    use_rerank: bool = False,
    language: str = "auto",
    api_key: str | None = None,
    client: httpx.Client | None = None,
) -> dict[str, object]:
    """Ask a question about an indexed repository via `POST /repositories/{repo_id}/chat`."""
    base = api_base_url.rstrip("/")
    payload: dict[str, object] = {
        "question": question.strip(),
        "mode": mode,
        "use_rerank": use_rerank,
        "language": language,
    }
    if conversation_id:
        payload["conversation_id"] = conversation_id

    with _client_ctx(client, timeout=120.0) as http_client:
        resp = http_client.post(
            f"{base}/repositories/{repo_id}/chat",
            json=payload,
            headers=_auth_headers(api_key),
        )
        _raise_for_api_error(resp, endpoint="/repositories")
        return dict(resp.json())


def list_repository_conversations_api(
    api_base_url: str,
    repo_id: str,
    *,
    api_key: str | None = None,
    client: httpx.Client | None = None,
) -> list[dict[str, object]]:
    """Fetch persisted Q&A conversations via `GET /repositories/{repo_id}/conversations`."""
    base = api_base_url.rstrip("/")
    with _client_ctx(client, timeout=30.0) as http_client:
        resp = http_client.get(
            f"{base}/repositories/{repo_id}/conversations",
            headers=_auth_headers(api_key),
        )
        _raise_for_api_error(resp, endpoint="/repositories")
        return list(resp.json())


def delete_repository_api(
    api_base_url: str,
    repo_id: str,
    *,
    api_key: str | None = None,
    client: httpx.Client | None = None,
) -> dict[str, object]:
    """Delete repository and its vector chunks via `DELETE /repositories/{repo_id}`."""
    base = api_base_url.rstrip("/")
    with _client_ctx(client, timeout=30.0) as http_client:
        resp = http_client.delete(
            f"{base}/repositories/{repo_id}",
            headers=_auth_headers(api_key),
        )
        _raise_for_api_error(resp, endpoint="/repositories")
        return dict(resp.json())
