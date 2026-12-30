"""Provider factory selecting hosted API, Ollama, or fake provider from Settings."""

from __future__ import annotations

from repopilot.config import Settings, get_settings
from repopilot.providers.base import EmbeddingProvider, LLMProvider, ProviderError
from repopilot.providers.fake import FakeEmbeddingProvider, FakeLLMProvider
from repopilot.providers.hosted import HostedEmbeddingProvider, HostedLLMProvider
from repopilot.providers.huggingface import (
    HuggingFaceLLMProvider,
    SentenceTransformerEmbeddingProvider,
)
from repopilot.providers.ollama import OllamaEmbeddingProvider, OllamaLLMProvider


def create_llm_provider(settings: Settings | None = None) -> LLMProvider:
    """Instantiate the configured LLM provider."""
    cfg = settings or get_settings()
    if cfg.llm_provider == "hosted":
        return HostedLLMProvider(
            base_url=cfg.hosted_api_base_url,
            api_key=cfg.hosted_api_key.get_secret_value(),
            model_name=cfg.hosted_llm_model,
        )
    if cfg.llm_provider == "ollama":
        return OllamaLLMProvider(
            base_url=cfg.ollama_base_url,
            model_name=cfg.ollama_llm_model,
        )
    if cfg.llm_provider == "huggingface":
        return HuggingFaceLLMProvider(
            model_name=cfg.hf_llm_model,
            load_in_4bit=cfg.hf_load_in_4bit,
            device=cfg.hf_device,
        )
    if cfg.llm_provider == "fake":
        return FakeLLMProvider()
    raise ProviderError(f"Unsupported LLM provider: {cfg.llm_provider}")


def create_embedding_provider(settings: Settings | None = None) -> EmbeddingProvider:
    """Instantiate the configured embedding provider."""
    cfg = settings or get_settings()
    if cfg.embedding_provider == "hosted":
        return HostedEmbeddingProvider(
            base_url=cfg.hosted_api_base_url,
            api_key=cfg.hosted_api_key.get_secret_value(),
            model_name=cfg.hosted_embedding_model,
            dimension=cfg.embedding_dim,
        )
    if cfg.embedding_provider == "ollama":
        return OllamaEmbeddingProvider(
            base_url=cfg.ollama_base_url,
            model_name=cfg.ollama_embedding_model,
            dimension=cfg.embedding_dim,
        )
    if cfg.embedding_provider == "huggingface":
        return SentenceTransformerEmbeddingProvider(
            model_name=cfg.hf_embedding_model,
            dimension=cfg.embedding_dim,
            batch_size=cfg.hf_embedding_batch_size,
            device=cfg.hf_device,
        )
    if cfg.embedding_provider == "fake":
        return FakeEmbeddingProvider(dimension=cfg.embedding_dim)
    raise ProviderError(f"Unsupported embedding provider: {cfg.embedding_provider}")
