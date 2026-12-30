"""Provider interfaces and implementations for LLMs and embeddings."""

from repopilot.providers.base import (
    ChatMessage,
    EmbeddingProvider,
    EmbeddingResult,
    LLMProvider,
    LLMResponse,
    ProviderError,
    TokenUsage,
)
from repopilot.providers.factory import create_embedding_provider, create_llm_provider
from repopilot.providers.fake import FakeEmbeddingProvider, FakeLLMProvider
from repopilot.providers.huggingface import (
    HuggingFaceLLMProvider,
    SentenceTransformerEmbeddingProvider,
    clear_hf_model_caches,
    detect_torch_device,
)

__all__ = [
    "ChatMessage",
    "EmbeddingProvider",
    "EmbeddingResult",
    "FakeEmbeddingProvider",
    "FakeLLMProvider",
    "HuggingFaceLLMProvider",
    "LLMProvider",
    "LLMResponse",
    "ProviderError",
    "SentenceTransformerEmbeddingProvider",
    "TokenUsage",
    "clear_hf_model_caches",
    "create_embedding_provider",
    "create_llm_provider",
    "detect_torch_device",
]
