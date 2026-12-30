"""Structured JSON logging configuration with secret redaction."""

from __future__ import annotations

import contextvars
import json
import logging
from datetime import UTC, datetime

from repopilot.ingestion.filters import redact_secrets

request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "repopilot_request_id",
    default=None,
)
run_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "repopilot_run_id",
    default=None,
)


class JsonLogFormatter(logging.Formatter):
    """Format log records as single-line JSON objects with secret scrubbing."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_secrets(record.getMessage()),
        }
        req_id = request_id_var.get()
        if req_id:
            payload["request_id"] = req_id
        run_id = run_id_var.get()
        if run_id:
            payload["run_id"] = run_id

        extra_fields = getattr(record, "extra_fields", None)
        if isinstance(extra_fields, dict):
            for key, value in extra_fields.items():
                payload[key] = redact_secrets(value) if isinstance(value, str) else value

        if record.exc_info:
            payload["exception"] = redact_secrets(self.formatException(record.exc_info))

        return json.dumps(payload, ensure_ascii=False)


def configure_logging(*, level: str = "INFO", json_format: bool = True) -> None:
    """Configure root logger for structured JSON or plain text output."""
    root = logging.getLogger("repopilot")
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    handler = logging.StreamHandler()
    if json_format:
        handler.setFormatter(JsonLogFormatter())
    else:
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    root.handlers.clear()
    root.addHandler(handler)
    root.propagate = False
