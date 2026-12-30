"""FastAPI application factory, lifecycle management, middleware, and entrypoint."""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Request, Response

from repopilot.api.errors import register_exception_handlers
from repopilot.api.routes import router
from repopilot.api.security import SlidingWindowRateLimiter
from repopilot.api.service import RunExecutor, RunManager
from repopilot.config import Settings, get_settings
from repopilot.db.engine import create_db_engine, init_db
from repopilot.db.run_store import InMemoryRunStore, PostgresRunStore, RunStore
from repopilot.logging_config import configure_logging, request_id_var

logger = logging.getLogger("repopilot.api.http")


def create_app(
    *,
    settings: Settings | None = None,
    executor: RunExecutor | None = None,
    run_store: RunStore | None = None,
    rate_limiter: SlidingWindowRateLimiter | None = None,
) -> FastAPI:
    """Build and configure the production-ready RepoPilot FastAPI application."""
    cfg = settings or get_settings()
    configure_logging(level=cfg.log_level, json_format=cfg.log_json)

    db_engine = None
    resolved_store: RunStore
    if run_store is not None:
        resolved_store = run_store
    elif cfg.llm_provider == "fake" and cfg.embedding_provider == "fake":
        resolved_store = InMemoryRunStore()
    else:
        db_engine = create_db_engine(cfg.database_url)
        try:
            init_db(db_engine)
        except Exception as exc:
            logger.warning("Database init deferred on startup: %s", exc)
        resolved_store = PostgresRunStore(db_engine)

    manager = RunManager(
        executor=executor,
        run_store=resolved_store,
        max_queue_size=cfg.job_queue_max_size,
        worker_count=cfg.job_worker_count,
    )
    limiter = rate_limiter or SlidingWindowRateLimiter(
        max_requests=cfg.rate_limit_requests,
        window_seconds=cfg.rate_limit_window_seconds,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await manager.start()
        try:
            yield
        finally:
            await manager.stop()

    app = FastAPI(
        title="RepoPilot API",
        version="0.1.0",
        description="Submit GitHub issues, stream agent progress, and inspect sandbox results.",
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.db_engine = db_engine
    app.state.run_manager = manager
    app.state.rate_limiter = limiter

    @app.middleware("http")
    async def _request_logging_middleware(request: Request, call_next) -> Response:
        req_id = request.headers.get("x-request-id") or str(uuid.uuid4())
        request.state.request_id = req_id
        token = request_id_var.set(req_id)
        started = time.perf_counter()
        try:
            response: Response = await call_next(request)
        finally:
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            request_id_var.reset(token)

        response.headers["X-Request-ID"] = req_id
        logger.info(
            "HTTP request",
            extra={
                "extra_fields": {
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "duration_ms": elapsed_ms,
                }
            },
        )
        return response

    register_exception_handlers(app)
    app.include_router(router)
    return app


app = create_app()


def run_server() -> None:
    """Launch uvicorn server."""
    uvicorn.run("repopilot.api.main:app", host="0.0.0.0", port=8000, reload=False)
