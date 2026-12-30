"""Local Ollama HTTP provider for LLM and embeddings."""

from __future__ import annotations

import httpx

from repopilot.providers.base import (
    ChatMessage,
    EmbeddingResult,
    LLMResponse,
    ProviderError,
    TokenUsage,
)


class OllamaLLMProvider:
    """Local Ollama `/api/chat` client."""

    def __init__(
        self,
        *,
        base_url: str,
        model_name: str,
        timeout_seconds: float = 120.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self._client = client or httpx.Client(timeout=timeout_seconds)

    def complete(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model_name,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }

        try:
            response = self._client.post(url, json=payload)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise ProviderError(f"Ollama LLM request failed: {exc}") from exc

        data = response.json()
        content = data.get("message", {}).get("content", "")
        usage = TokenUsage(
            prompt_tokens=int(data.get("prompt_eval_count", 0)),
            completion_tokens=int(data.get("eval_count", 0)),
            cost_usd=0.0,
        )
        return LLMResponse(content=content, model=data.get("model", self.model_name), usage=usage)


class OllamaEmbeddingProvider:
    """Local Ollama `/api/embed` client."""

    def __init__(
        self,
        *,
        base_url: str,
        model_name: str,
        dimension: int,
        batch_size: int = 32,
        timeout_seconds: float = 120.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.dimension = dimension
        self.batch_size = batch_size
        self._client = client or httpx.Client(timeout=timeout_seconds)

    def embed_texts(self, texts: list[str]) -> EmbeddingResult:
        if not texts:
            return EmbeddingResult(vectors=[], model=self.model_name)

        url = f"{self.base_url}/api/embed"
        all_vectors: list[list[float]] = []

        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            payload = {"model": self.model_name, "input": batch}
            try:
                response = self._client.post(url, json=payload)
                response.raise_for_status()
            except httpx.HTTPError as exc:
                raise ProviderError(f"Ollama embedding request failed: {exc}") from exc

            data = response.json()
            raw_vectors = data.get("embeddings") or []
            if len(raw_vectors) != len(batch):
                raise ProviderError(
                    f"Expected {len(batch)} Ollama embeddings, received {len(raw_vectors)}."
                )

            for idx, vec in enumerate(raw_vectors):
                float_vec = [float(v) for v in vec]
                if len(float_vec) != self.dimension:
                    raise ProviderError(
                        f"Ollama embedding dimension mismatch at index {idx}: "
                        f"expected {self.dimension}, got {len(float_vec)}."
                    )
                all_vectors.append(float_vec)

        return EmbeddingResult(vectors=all_vectors, model=self.model_name)
