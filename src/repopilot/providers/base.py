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
