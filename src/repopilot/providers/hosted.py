"""Hosted OpenAI-compatible HTTP provider for LLM and embeddings."""

from __future__ import annotations

import httpx

from repopilot.providers.base import (
    ChatMessage,
    EmbeddingResult,
    LLMResponse,
    ProviderError,
    TokenUsage,
)


def _validate_vectors(vectors: list[list[float]], expected_dim: int) -> None:
    for idx, vec in enumerate(vectors):
        if len(vec) != expected_dim:
            raise ProviderError(
                f"Embedding dimension mismatch at index {idx}: "
                f"expected {expected_dim}, got {len(vec)}."
            )


class HostedLLMProvider:
    """OpenAI-compatible `/chat/completions` client using httpx."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model_name: str,
        timeout_seconds: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        if not api_key:
            raise ProviderError("HOSTED_API_KEY must be set when LLM_PROVIDER=hosted.")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model_name = model_name
        self._client = client or httpx.Client(timeout=timeout_seconds)

    def complete(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model_name,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}

        try:
            response = self._client.post(url, json=payload, headers=headers)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise ProviderError(f"Hosted LLM request failed: {exc}") from exc

        data = response.json()
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError("Hosted LLM response contained no choices.")

        content = choices[0].get("message", {}).get("content", "")
        raw_usage = data.get("usage") or {}
        usage = TokenUsage(
            prompt_tokens=int(raw_usage.get("prompt_tokens", 0)),
            completion_tokens=int(raw_usage.get("completion_tokens", 0)),
        )
        return LLMResponse(content=content, model=data.get("model", self.model_name), usage=usage)


class HostedEmbeddingProvider:
    """OpenAI-compatible `/embeddings` client using httpx."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model_name: str,
        dimension: int,
        batch_size: int = 64,
        timeout_seconds: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        if not api_key:
            raise ProviderError("HOSTED_API_KEY must be set when EMBEDDING_PROVIDER=hosted.")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model_name = model_name
        self.dimension = dimension
        self.batch_size = batch_size
        self._client = client or httpx.Client(timeout=timeout_seconds)

    def embed_texts(self, texts: list[str]) -> EmbeddingResult:
        if not texts:
            return EmbeddingResult(vectors=[], model=self.model_name)

        url = f"{self.base_url}/embeddings"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        all_vectors: list[list[float]] = []
        total_prompt_tokens = 0

        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            payload = {"model": self.model_name, "input": batch}
            try:
                response = self._client.post(url, json=payload, headers=headers)
                response.raise_for_status()
            except httpx.HTTPError as exc:
                raise ProviderError(f"Hosted embedding request failed: {exc}") from exc

            data = response.json()
            items = sorted(data.get("data", []), key=lambda item: item["index"])
            batch_vectors = [[float(v) for v in item["embedding"]] for item in items]
            if len(batch_vectors) != len(batch):
                raise ProviderError(
                    f"Expected {len(batch)} embeddings, received {len(batch_vectors)}."
                )
            _validate_vectors(batch_vectors, self.dimension)
            all_vectors.extend(batch_vectors)

            raw_usage = data.get("usage") or {}
            total_prompt_tokens += int(raw_usage.get("prompt_tokens", 0))

        return EmbeddingResult(
            vectors=all_vectors,
            model=self.model_name,
            usage=TokenUsage(prompt_tokens=total_prompt_tokens),
        )
