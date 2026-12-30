"""Unit tests for configuration and provider adapters."""

from __future__ import annotations

import json

import httpx
import pytest
from pydantic import SecretStr

from repopilot.config import Settings
from repopilot.providers import (
    ChatMessage,
    FakeEmbeddingProvider,
    FakeLLMProvider,
    ProviderError,
    create_embedding_provider,
    create_llm_provider,
)
from repopilot.providers.hosted import HostedEmbeddingProvider, HostedLLMProvider
from repopilot.providers.ollama import OllamaEmbeddingProvider, OllamaLLMProvider


def test_settings_defaults_and_active_embedding_model() -> None:
    hosted_cfg = Settings(_env_file=None, embedding_provider="hosted")
    assert hosted_cfg.active_embedding_model() == "text-embedding-3-small"

    ollama_cfg = Settings(_env_file=None, embedding_provider="ollama")
    assert ollama_cfg.active_embedding_model() == "nomic-embed-text"

    fake_cfg = Settings(_env_file=None, embedding_provider="fake")
    assert fake_cfg.active_embedding_model() == "fake-embedding"


def test_fake_llm_and_embedding_providers() -> None:
    llm = FakeLLMProvider(responses=["first reply", "second reply"])
    r1 = llm.complete([ChatMessage(role="user", content="hello world")])
    r2 = llm.complete([ChatMessage(role="user", content="second call")])
    assert r1.content == "first reply"
    assert r2.content == "second reply"
    assert r1.usage.prompt_tokens == 2
    assert r1.usage.cost_usd == 0.0

    embedder = FakeEmbeddingProvider(dimension=32)
    res = embedder.embed_texts(["def parse_config(): pass", "def parse_config(): return 1"])
    assert len(res.vectors) == 2
    assert len(res.vectors[0]) == 32
    # L2-normalized vectors have unit norm
    norm = sum(x * x for x in res.vectors[0]) ** 0.5
    assert norm == pytest.approx(1.0, abs=1e-6)


def test_factory_builds_expected_providers() -> None:
    fake_cfg = Settings(
        _env_file=None,
        llm_provider="fake",
        embedding_provider="fake",
        embedding_dim=16,
    )
    assert isinstance(create_llm_provider(fake_cfg), FakeLLMProvider)
    emb = create_embedding_provider(fake_cfg)
    assert isinstance(emb, FakeEmbeddingProvider)
    assert emb.dimension == 16

    hosted_missing_key = Settings(
        _env_file=None,
        llm_provider="hosted",
        hosted_api_key=SecretStr(""),
    )
    with pytest.raises(ProviderError, match="HOSTED_API_KEY"):
        create_llm_provider(hosted_missing_key)


def test_hosted_providers_with_mock_transport() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(
                200,
                json={
                    "model": "gpt-4o-mini",
                    "choices": [{"message": {"content": "patch ready"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 4},
                },
            )
        body = json.loads(request.content.decode("utf-8"))
        assert len(body["input"]) == 2
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.0, 1.0, 0.0, 0.0]},
                    {"index": 0, "embedding": [1.0, 0.0, 0.0, 0.0]},
                ],
                "usage": {"prompt_tokens": 6},
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    llm = HostedLLMProvider(
        base_url="https://api.example.com/v1",
        api_key="test-key",
        model_name="gpt-4o-mini",
        client=client,
    )
    resp = llm.complete([ChatMessage(role="user", content="hi")])
    assert resp.content == "patch ready"
    assert resp.usage.total_tokens == 14

    emb = HostedEmbeddingProvider(
        base_url="https://api.example.com/v1",
        api_key="test-key",
        model_name="text-embedding-3-small",
        dimension=4,
        client=client,
    )
    vec_res = emb.embed_texts(["a", "b"])
    assert vec_res.vectors == [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]


def test_ollama_providers_with_mock_transport() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/api/chat"):
            return httpx.Response(
                200,
                json={
                    "model": "qwen2.5-coder:7b",
                    "message": {"content": "local reply"},
                    "prompt_eval_count": 7,
                    "eval_count": 3,
                },
            )
        return httpx.Response(
            200,
            json={"embeddings": [[0.5, 0.5, 0.5, 0.5]]},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    llm = OllamaLLMProvider(
        base_url="http://localhost:11434",
        model_name="qwen2.5-coder:7b",
        client=client,
    )
    resp = llm.complete([ChatMessage(role="user", content="hi")])
    assert resp.content == "local reply"
    assert resp.usage.total_tokens == 10

    emb = OllamaEmbeddingProvider(
        base_url="http://localhost:11434",
        model_name="nomic-embed-text",
        dimension=4,
        client=client,
    )
    vec_res = emb.embed_texts(["hello"])
    assert vec_res.vectors == [[0.5, 0.5, 0.5, 0.5]]
