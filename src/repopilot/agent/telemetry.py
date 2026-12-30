"""Step logging, token counting, cost estimation, and per-run spend cap."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field

from repopilot.providers.base import TokenUsage, estimate_cost_usd


@dataclass(frozen=True, slots=True)
class StepLog:
    """Structured telemetry record for a single LangGraph node execution."""

    step_index: int
    node_name: str
    duration_ms: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    input_summary: dict[str, object]
    output_summary: dict[str, object]

    def to_dict(self) -> dict[str, object]:
        """Serialize to JSON-compatible dict for state and DB storage."""
        return asdict(self)


@dataclass
class RunTracker:
    """Accumulates step logs, tokens, cost, and elapsed time for one agent run."""

    max_cost_usd: float = 0.50
    on_step: Callable[[StepLog], None] | None = None
    steps: list[StepLog] = field(default_factory=list)
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_cost_usd: float = 0.0
    total_duration_ms: float = 0.0

    @property
    def budget_exceeded(self) -> bool:
        """Return True once accumulated spend reaches or exceeds `max_cost_usd`."""
        return self.total_cost_usd >= self.max_cost_usd

    def record_step(
        self,
        *,
        node_name: str,
        duration_ms: float,
        model_name: str = "none",
        usage: TokenUsage | None = None,
        input_summary: dict[str, object] | None = None,
        output_summary: dict[str, object] | None = None,
    ) -> StepLog:
        """Append a step record, update totals, and notify optional stream callback."""
        u = usage or TokenUsage()
        step_cost = estimate_cost_usd(model_name, u)
        step = StepLog(
            step_index=len(self.steps) + 1,
            node_name=node_name,
            duration_ms=round(duration_ms, 2),
            prompt_tokens=u.prompt_tokens,
            completion_tokens=u.completion_tokens,
            cost_usd=round(step_cost, 8),
            input_summary=input_summary or {},
            output_summary=output_summary or {},
        )
        self.steps.append(step)
        self.total_prompt_tokens += u.prompt_tokens
        self.total_completion_tokens += u.completion_tokens
        self.total_cost_usd = round(self.total_cost_usd + step_cost, 8)
        self.total_duration_ms = round(self.total_duration_ms + duration_ms, 2)
        if self.on_step is not None:
            self.on_step(step)
        return step
