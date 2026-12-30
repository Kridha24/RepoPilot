"""Bounded background job queue, persistent run store, and SSE broadcaster."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import asdict, dataclass, field
from typing import Protocol

from repopilot.agent.graph import run_agent_for_issue
from repopilot.agent.state import AgentRunResult
from repopilot.agent.telemetry import StepLog
from repopilot.api.errors import QueueFullError
from repopilot.api.schemas import CitationSchema, CreateRunRequest, RunDetailResponse
from repopilot.config import Settings, get_settings
from repopilot.db.engine import create_db_engine, init_db
from repopilot.db.repository import ChunkStore, InMemoryChunkStore, PostgresChunkStore
from repopilot.db.run_store import InMemoryRunStore, RunStore
from repopilot.logging_config import run_id_var
from repopilot.providers.base import EmbeddingProvider, LLMProvider
from repopilot.providers.factory import create_embedding_provider, create_llm_provider
from repopilot.retrieval.github_issue import fetch_github_issue
from repopilot.sandbox.docker_runner import DockerSandboxRunner, SandboxRunner

logger = logging.getLogger("repopilot.api.queue")

TERMINAL_STATUSES = frozenset({"succeeded", "failed", "budget_exceeded"})


@dataclass(frozen=True, slots=True)
class StreamEvent:
    """Single Server-Sent Event frame emitted for a run."""

    event: str
    data: dict[str, object]

    def format_sse(self) -> str:
        """Encode as an SSE wire frame."""
        payload = json.dumps(self.data, ensure_ascii=False)
        return f"event: {self.event}\ndata: {payload}\n\n"


@dataclass
class ManagedRun:
    """Active run tracking live SSE subscribers and buffered events."""

    detail: RunDetailResponse
    events: list[StreamEvent] = field(default_factory=list)
    subscribers: list[asyncio.Queue[StreamEvent | None]] = field(default_factory=list)


class RunExecutor(Protocol):
    """Protocol for executing a run synchronously inside a worker thread."""

    def __call__(
        self,
        request: CreateRunRequest,
        *,
        on_step: Callable[[StepLog], None],
    ) -> tuple[str, AgentRunResult]:
        """Return `(issue_title, AgentRunResult)` for the given request."""
        ...


def build_default_executor(settings: Settings | None = None) -> RunExecutor:
    """Create the default executor wired from `Settings`."""
    cfg = settings or get_settings()
    shared_memory_store: InMemoryChunkStore | None = (
        InMemoryChunkStore()
        if cfg.llm_provider == "fake" and cfg.embedding_provider == "fake"
        else None
    )

    def _execute(
        request: CreateRunRequest,
        *,
        on_step: Callable[[StepLog], None],
    ) -> tuple[str, AgentRunResult]:
        token = cfg.github_token.get_secret_value()
        issue = fetch_github_issue(request.issue_url, github_token=token)

        store: ChunkStore
        if shared_memory_store is not None:
            store = shared_memory_store
        else:
            engine = create_db_engine(cfg.database_url)
            init_db(engine)
            store = PostgresChunkStore(engine)

        embedder: EmbeddingProvider = create_embedding_provider(cfg)
        llm: LLMProvider = create_llm_provider(cfg)
        sandbox: SandboxRunner = DockerSandboxRunner()

        result = run_agent_for_issue(
            repo_url=request.repo_source or issue.repo_url,
            issue_url=issue.url,
            issue_title=issue.title,
            issue_body=issue.body,
            store=store,
            embedder=embedder,
            llm=llm,
            sandbox=sandbox,
            commit_sha=request.commit_sha,
            settings=cfg,
            max_retries=request.max_retries,
            on_step=on_step,
        )
        return issue.title, result

    return _execute


class RunManager:
    """Bounded async job queue + RunStore persistence + live SSE broadcasting."""

    def __init__(
        self,
        executor: RunExecutor | None = None,
        *,
        run_store: RunStore | None = None,
        max_queue_size: int = 32,
        worker_count: int = 2,
    ) -> None:
        self._executor = executor or build_default_executor()
        self._store: RunStore = run_store or InMemoryRunStore()
        self._max_queue_size = max_queue_size
        self._worker_count = worker_count
        self._active: dict[str, ManagedRun] = {}
        self._queue: asyncio.Queue[
            tuple[ManagedRun, CreateRunRequest, asyncio.AbstractEventLoop]
        ] = asyncio.Queue(maxsize=max_queue_size)
        self._workers: list[asyncio.Task[None]] = []
        self._started = False

    @property
    def queue_depth(self) -> int:
        return self._queue.qsize()

    @property
    def max_queue_size(self) -> int:
        return self._max_queue_size

    async def start(self) -> None:
        """Start the bounded worker pool."""
        if self._started:
            return
        self._started = True
        for idx in range(self._worker_count):
            task = asyncio.create_task(self._worker_loop(idx), name=f"repopilot-worker-{idx}")
            self._workers.append(task)

    async def stop(self) -> None:
        """Gracefully cancel worker tasks on shutdown."""
        if not self._started:
            return
        for task in self._workers:
            task.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()
        self._started = False

    def get_run(self, run_id: str) -> RunDetailResponse | None:
        managed = self._active.get(run_id)
        if managed is not None:
            return managed.detail
        return self._store.get_run(run_id)

    def list_runs(self, *, limit: int = 20) -> list[RunDetailResponse]:
        return self._store.list_runs(limit=limit)

    def _publish(
        self,
        managed: ManagedRun,
        event: StreamEvent,
        *,
        close_streams: bool = False,
    ) -> None:
        managed.events.append(event)
        for queue in list(managed.subscribers):
            queue.put_nowait(event)
            if close_streams:
                queue.put_nowait(None)

    async def submit_run(self, request: CreateRunRequest) -> RunDetailResponse:
        if not self._started:
            await self.start()

        if self._queue.full():
            raise QueueFullError(
                f"Job queue is full (capacity={self._max_queue_size}); please retry shortly."
            )

        run_id = str(uuid.uuid4())
        detail = RunDetailResponse(
            run_id=run_id,
            status="queued",
            issue_url=request.issue_url,
        )
        self._store.create_run(detail)
        managed = ManagedRun(detail=detail)
        self._active[run_id] = managed

        loop = asyncio.get_running_loop()
        self._queue.put_nowait((managed, request, loop))
        logger.info(
            "Enqueued run",
            extra={"extra_fields": {"run_id": run_id, "queue_depth": self._queue.qsize()}},
        )
        return detail

    async def _worker_loop(self, worker_id: int) -> None:
        while True:
            managed, request, loop = await self._queue.get()
            token = run_id_var.set(managed.detail.run_id)
            try:
                logger.info(
                    "Worker starting run",
                    extra={"extra_fields": {"worker_id": worker_id}},
                )
                await self._execute_managed_run(managed, request, loop)
            finally:
                run_id_var.reset(token)
                self._queue.task_done()

    async def _execute_managed_run(
        self,
        managed: ManagedRun,
        request: CreateRunRequest,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        managed.detail.status = "running"
        self._store.save_run(managed.detail)
        self._publish(
            managed,
            StreamEvent(
                event="status",
                data={"run_id": managed.detail.run_id, "status": "running"},
            ),
        )

        def on_step(step: StepLog) -> None:
            step_payload = step.to_dict()

            def _emit() -> None:
                managed.detail.steps.append(step_payload)
                self._publish(managed, StreamEvent(event="step", data=step_payload))

            loop.call_soon_threadsafe(_emit)

        try:
            issue_title, result = await asyncio.to_thread(
                self._executor,
                request,
                on_step=on_step,
            )
            managed.detail = RunDetailResponse(
                run_id=managed.detail.run_id,
                status=result.status,
                issue_url=result.issue_url,
                issue_title=issue_title,
                commit_sha=result.commit_sha,
                candidate_files=result.candidate_files,
                root_cause_explanation=result.root_cause_explanation,
                citations=[CitationSchema(**asdict(c)) for c in result.citations],
                proposed_diff=result.proposed_diff,
                modified_files=result.modified_files,
                sandbox_executed=result.sandbox_executed,
                tests_passed=result.tests_passed,
                test_output=result.test_output,
                review_feedback=result.review_feedback,
                retry_count=result.retry_count,
                budget_exceeded=result.budget_exceeded,
                total_prompt_tokens=result.total_prompt_tokens,
                total_completion_tokens=result.total_completion_tokens,
                total_cost_usd=result.total_cost_usd,
                total_duration_ms=result.total_duration_ms,
                steps=result.steps,
            )
            self._store.save_run(managed.detail)
            logger.info(
                "Run finished",
                extra={
                    "extra_fields": {
                        "status": managed.detail.status,
                        "tests_passed": managed.detail.tests_passed,
                        "cost_usd": managed.detail.total_cost_usd,
                    }
                },
            )
            self._publish(
                managed,
                StreamEvent(
                    event="done",
                    data={
                        "run_id": managed.detail.run_id,
                        "status": managed.detail.status,
                        "tests_passed": managed.detail.tests_passed,
                    },
                ),
                close_streams=True,
            )
        except Exception as exc:
            managed.detail.status = "failed"
            managed.detail.error = str(exc)
            self._store.save_run(managed.detail)
            logger.error(
                "Run failed",
                extra={"extra_fields": {"error": str(exc)}},
            )
            self._publish(
                managed,
                StreamEvent(
                    event="error",
                    data={
                        "run_id": managed.detail.run_id,
                        "status": "failed",
                        "error": str(exc),
                    },
                ),
                close_streams=True,
            )

    async def stream_events(self, run_id: str) -> AsyncIterator[str]:
        """Yield past and live SSE frames for `run_id` until terminal status."""
        managed = self._active.get(run_id)
        if managed is None:
            stored = self._store.get_run(run_id)
            if stored is not None:
                for step in stored.steps:
                    yield StreamEvent(event="step", data=step).format_sse()
                yield StreamEvent(
                    event="done" if stored.error is None else "error",
                    data={
                        "run_id": stored.run_id,
                        "status": stored.status,
                        "tests_passed": stored.tests_passed,
                    },
                ).format_sse()
            return

        queue: asyncio.Queue[StreamEvent | None] = asyncio.Queue()
        for existing in list(managed.events):
            yield existing.format_sse()

        if managed.detail.status in TERMINAL_STATUSES:
            return

        managed.subscribers.append(queue)
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield item.format_sse()
        finally:
            if queue in managed.subscribers:
                managed.subscribers.remove(queue)
