"""API key authentication and sliding-window rate limiting dependencies."""

from __future__ import annotations

import secrets
import threading
import time
from collections import deque

from fastapi import HTTPException, Request, status

from repopilot.config import Settings


class SlidingWindowRateLimiter:
    """In-memory sliding-window rate limiter keyed by client identity."""

    def __init__(self, *, max_requests: int = 10, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str, *, now: float | None = None) -> tuple[bool, int]:
        """Record a request if within limit, or return `(False, retry_after_seconds)`."""
        ts = time.monotonic() if now is None else now
        cutoff = ts - self.window_seconds

        with self._lock:
            bucket = self._buckets.setdefault(key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self.max_requests:
                retry_after = max(1, int(self.window_seconds - (ts - bucket[0])) + 1)
                return False, retry_after

            bucket.append(ts)
            return True, 0


def extract_api_key(request: Request) -> str | None:
    """Read API key from `X-API-Key` header or `Authorization: Bearer` header."""
    header_key = request.headers.get("x-api-key")
    if header_key:
        return header_key.strip()

    auth = request.headers.get("authorization")
    if auth and auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return None


def require_api_auth(request: Request) -> str:
    """FastAPI dependency enforcing API key authentication when enabled."""
    settings: Settings = request.app.state.settings
    expected = settings.api_auth_key.get_secret_value().strip()
    must_auth = settings.require_auth or bool(expected)

    if not must_auth:
        return "anonymous"

    if not expected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication is enabled but API_AUTH_KEY is not configured.",
        )

    provided = extract_api_key(request)
    if not provided or not secrets.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return "authenticated"


def enforce_rate_limit(request: Request) -> None:
    """FastAPI dependency enforcing per-client rate limits on run submissions."""
    limiter: SlidingWindowRateLimiter = request.app.state.rate_limiter
    client_ip = request.client.host if request.client else "unknown"
    api_key = extract_api_key(request)
    bucket_key = f"key:{hash(api_key)}" if api_key else f"ip:{client_ip}"

    allowed, retry_after = limiter.check(bucket_key)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Try again later.",
            headers={"Retry-After": str(retry_after)},
        )
