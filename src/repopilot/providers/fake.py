"""Deterministic fake LLM and embedding providers for offline tests."""

from __future__ import annotations

import hashlib
import math
import re

from repopilot.providers.base import ChatMessage, EmbeddingResult, LLMResponse, TokenUsage

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class FakeLLMProvider:
    """Deterministic test double for `LLMProvider`."""

    def __init__(
        self,
        responses: list[str] | None = None,
        *,
        model_name: str = "fake-llm",
    ) -> None:
        self.model_name = model_name
        self._responses = list(responses or ["ok"])
        self.calls: list[list[ChatMessage]] = []

    def complete(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        del temperature, max_tokens
        self.calls.append(list(messages))
        idx = min(len(self.calls) - 1, len(self._responses) - 1)
        reply = self._responses[idx]
        prompt_tokens = sum(len(m.content.split()) for m in messages)
        completion_tokens = len(reply.split())
        return LLMResponse(
            content=reply,
            model=self.model_name,
            usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cost_usd=0.0,
            ),
        )


class FakeEmbeddingProvider:
    """Deterministic, normalized hash-based embedder for fast offline testing.

    Maps lexical tokens into a fixed-dimension L2-normalized vector so that
    texts sharing identifiers have higher cosine similarity than unrelated texts.
    """

    def __init__(self, dimension: int = 64, *, model_name: str = "fake-embedding") -> None:
        self.dimension = dimension
        self.model_name = model_name
        self.call_count = 0

    def embed_texts(self, texts: list[str]) -> EmbeddingResult:
        self.call_count += 1
        vectors = [self._embed_one(text) for text in texts]
        prompt_tokens = sum(max(1, len(t.split())) for t in texts)
        return EmbeddingResult(
            vectors=vectors,
            model=self.model_name,
            usage=TokenUsage(prompt_tokens=prompt_tokens, cost_usd=0.0),
        )

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        tokens = _TOKEN_RE.findall(text.lower()) or [text.lower()]
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dimension
            sign = 1.0 if (digest[4] % 2 == 0) else -1.0
            vec[bucket] += sign

        norm = math.sqrt(sum(x * x for x in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [x / norm for x in vec]
