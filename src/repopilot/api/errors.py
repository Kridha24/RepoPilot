"""Structured HTTP error payloads and exception handlers."""

from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from repopilot.logging_config import request_id_var

logger = logging.getLogger("repopilot.api")


class QueueFullError(RuntimeError):
    """Raised when the bounded job queue cannot accept another run."""


class ErrorResponse(BaseModel):
    """Consistent JSON error envelope returned across all API error responses."""

    error: str
    detail: object
    request_id: str | None = None


def _get_req_id(request: Request) -> str | None:
    return request_id_var.get() or getattr(request.state, "request_id", None)


def register_exception_handlers(app: FastAPI) -> None:
    """Attach structured JSON error handlers without leaking secrets or tracebacks."""

    @app.exception_handler(HTTPException)
    async def _http_exc_handler(request: Request, exc: HTTPException) -> JSONResponse:
        req_id = _get_req_id(request)
        payload = ErrorResponse(
            error="http_error",
            detail=exc.detail,
            request_id=req_id,
        )
        headers = dict(exc.headers or {})
        if req_id:
            headers.setdefault("X-Request-ID", req_id)
        return JSONResponse(
            status_code=exc.status_code,
            content=jsonable_encoder(payload),
            headers=headers,
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_exc_handler(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        req_id = _get_req_id(request)
        payload = ErrorResponse(
            error="validation_error",
            detail=jsonable_encoder(exc.errors()),
            request_id=req_id,
        )
        headers = {"X-Request-ID": req_id} if req_id else None
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=payload.model_dump(),
            headers=headers,
        )

    @app.exception_handler(QueueFullError)
    async def _queue_full_handler(request: Request, exc: QueueFullError) -> JSONResponse:
        req_id = _get_req_id(request)
        payload = ErrorResponse(
            error="queue_full",
            detail=str(exc),
            request_id=req_id,
        )
        headers = {"X-Request-ID": req_id} if req_id else None
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=payload.model_dump(),
            headers=headers,
        )

    @app.exception_handler(Exception)
    async def _unhandled_exc_handler(request: Request, exc: Exception) -> JSONResponse:
        req_id = _get_req_id(request)
        logger.exception(
            "Unhandled API error",
            extra={"extra_fields": {"type": type(exc).__name__}},
        )
        payload = ErrorResponse(
            error="internal_server_error",
            detail="An unexpected internal error occurred.",
            request_id=req_id,
        )
        headers = {"X-Request-ID": req_id} if req_id else None
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=payload.model_dump(),
            headers=headers,
        )
