"""Abstract protocols and shared data models for LLM and embedding providers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable


class ProviderError(RuntimeError):
    """Raised when an LLM or embedding provider request fails."""


@dataclass(frozen=True, slots=True)
class ChatMessage:
    """Single message in a chat completion request."""

    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Token counts and estimated USD cost for a provider call."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0

    @property
    def total_tokens(self) -> int:
        """Total tokens consumed."""
        return self.prompt_tokens + self.completion_tokens


# Approximate USD per 1M tokens (input, output) for common hosted models.
# Local Ollama and fake providers default to $0.00.
_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "text-embedding-3-small": (0.02, 0.00),
    "text-embedding-3-large": (0.13, 0.00),
}


def estimate_cost_usd(model_name: str, usage: TokenUsage) -> float:
    """Estimate USD cost from token counts unless already provided by the adapter."""
    if usage.cost_usd > 0.0:
        return usage.cost_usd
    lower = model_name.lower()
    if lower.startswith("fake"):
        return 0.0
    rates = _MODEL_PRICING_PER_1M.get(lower)
    if rates is None:
        return 0.0
    in_rate, out_rate = rates
    return (usage.prompt_tokens * in_rate + usage.completion_tokens * out_rate) / 1_000_000.0


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Result returned by an LLM chat completion call."""

    content: str
    model: str
    usage: TokenUsage = field(default_factory=TokenUsage)


@dataclass(frozen=True, slots=True)
class EmbeddingResult:
    """Result returned by an embedding call."""

    vectors: list[list[float]]
    model: str
    usage: TokenUsage = field(default_factory=TokenUsage)


@runtime_checkable
class LLMProvider(Protocol):
    """Unified interface for hosted and local LLM providers."""

    model_name: str

    def complete(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        """Generate a completion for the given chat messages."""
        ...


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Unified interface for hosted and local embedding providers."""

    model_name: str
    dimension: int

    def embed_texts(self, texts: list[str]) -> EmbeddingResult:
        """Embed a batch of texts into fixed-dimension float vectors."""
        ...
