"""Offline unit tests for Hugging Face LLM and SentenceTransformer adapters."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

import pytest

from repopilot.config import Settings
from repopilot.providers import (
    ChatMessage,
    EmbeddingProvider,
    HuggingFaceLLMProvider,
    LLMProvider,
    ProviderError,
    SentenceTransformerEmbeddingProvider,
    create_embedding_provider,
    create_llm_provider,
)


class _FakeTensor:
    def __init__(self, data: list[list[int]]) -> None:
        self._data = data
        self.shape = (len(data), len(data[0]) if data else 0)

    def to(self, _device: object) -> _FakeTensor:
        return self

    def __getitem__(self, idx: int) -> list[int]:
        return self._data[idx]


class _FakeTokenizer:
    def __init__(self) -> None:
        self.pad_token_id: int | None = None
        self.eos_token_id: int = 2

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        assert tokenize is False
        assert add_generation_prompt is True
        return "\n".join(f"{m['role']}:{m['content']}" for m in messages)

    def __call__(self, text: str, *, return_tensors: str = "pt") -> dict[str, _FakeTensor]:
        assert return_tensors == "pt"
        token_count = max(1, len(text.split()))
        return {"input_ids": _FakeTensor([list(range(token_count))])}

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool = True) -> str:
        assert skip_special_tokens is True
        return f"decoded({len(token_ids)} tokens)"


class _FakeCausalModel:
    def __init__(self, *, fail_above_tokens: int | None = None) -> None:
        self.device = "cuda:0"
        self.fail_above_tokens = fail_above_tokens
        self.calls: list[int] = []

    def eval(self) -> None:
        return None

    def generate(self, **kwargs: Any) -> _FakeTensor:
        max_new_tokens = int(kwargs["max_new_tokens"])
        self.calls.append(max_new_tokens)
        if self.fail_above_tokens is not None and max_new_tokens > self.fail_above_tokens:
            raise RuntimeError("CUDA out of memory while generating")
        prompt_len = kwargs["input_ids"].shape[-1]
        return _FakeTensor([list(range(prompt_len + 4))])


def _make_fake_torch(*, cuda_available: bool = True) -> SimpleNamespace:
    class _NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: object) -> None:
            return None

    cuda_ns = SimpleNamespace(
        is_available=lambda: cuda_available,
        reset_peak_memory_stats=lambda: None,
        max_memory_allocated=lambda: 512 * 1024 * 1024,
        empty_cache=lambda: None,
    )
    return SimpleNamespace(
        cuda=cuda_ns,
        no_grad=lambda: _NoGrad(),
        float16="float16",
        float32="float32",
    )


def test_huggingface_llm_injected_complete_and_oom_token_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_torch = _make_fake_torch(cuda_available=True)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    model = _FakeCausalModel(fail_above_tokens=1500)
    tokenizer = _FakeTokenizer()
    provider = HuggingFaceLLMProvider(
        model_name="Qwen/Qwen2.5-Coder-7B-Instruct",
        model=model,
        tokenizer=tokenizer,
    )
    assert isinstance(provider, LLMProvider)

    resp = provider.complete(
        [ChatMessage(role="user", content="explain bug in parser")],
        max_tokens=2048,
    )
    assert model.calls == [2048, 1024]
    assert resp.content == "decoded(4 tokens)"
    assert resp.model == "Qwen/Qwen2.5-Coder-7B-Instruct"
    assert resp.usage.prompt_tokens > 0
    assert resp.usage.completion_tokens == 4
    assert resp.usage.cost_usd == 0.0
    assert provider.last_gpu_memory_mb == 512.0


def test_huggingface_llm_init_falls_back_on_oom(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_torch = _make_fake_torch(cuda_available=True)
    loaded_attempts: list[str] = []

    class _FakeBNBConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class _FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(_name: str) -> _FakeTokenizer:
            return _FakeTokenizer()

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(name: str, **_kwargs: Any) -> _FakeCausalModel:
            loaded_attempts.append(name)
            if name == "Qwen/Qwen2.5-Coder-7B-Instruct":
                raise RuntimeError("CUDA out of memory")
            return _FakeCausalModel()

    fake_transformers = SimpleNamespace(
        AutoTokenizer=_FakeAutoTokenizer,
        AutoModelForCausalLM=_FakeAutoModel,
        BitsAndBytesConfig=_FakeBNBConfig,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "bitsandbytes", SimpleNamespace())

    provider = HuggingFaceLLMProvider(
        model_name="Qwen/Qwen2.5-Coder-7B-Instruct",
        load_in_4bit=True,
    )
    assert loaded_attempts == [
        "Qwen/Qwen2.5-Coder-7B-Instruct",
        "Qwen/Qwen2.5-Coder-3B-Instruct",
    ]
    assert provider.model_name == "Qwen/Qwen2.5-Coder-3B-Instruct"


class _FakeSTModel:
    def __init__(self, dim: int = 768, *, fail_above_batch: int | None = None) -> None:
        self._dim = dim
        self.fail_above_batch = fail_above_batch
        self.batch_sizes: list[int] = []

    def get_sentence_embedding_dimension(self) -> int:
        return self._dim

    def encode(
        self,
        texts: list[str],
        *,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> list[list[float]]:
        assert normalize_embeddings is True
        assert show_progress_bar is False
        self.batch_sizes.append(batch_size)
        if self.fail_above_batch is not None and batch_size > self.fail_above_batch:
            raise RuntimeError("CUDA out of memory during encode")
        return [[0.25] * self._dim for _ in texts]


def test_sentence_transformer_embedding_protocol_dim_check_and_oom_backoff() -> None:
    st_model = _FakeSTModel(dim=768, fail_above_batch=8)
    embedder = SentenceTransformerEmbeddingProvider(
        model_name="BAAI/bge-base-en-v1.5",
        dimension=768,
        batch_size=32,
        model=st_model,
    )
    assert isinstance(embedder, EmbeddingProvider)
    assert embedder.dimension == 768

    empty_res = embedder.embed_texts([])
    assert empty_res.vectors == []

    res = embedder.embed_texts(["def foo(): pass", "class Bar: pass"])
    assert st_model.batch_sizes == [32, 16, 8]
    assert len(res.vectors) == 2
    assert len(res.vectors[0]) == 768
    assert res.usage.cost_usd == 0.0

    with pytest.raises(ProviderError, match="dimension mismatch"):
        SentenceTransformerEmbeddingProvider(
            model_name="BAAI/bge-base-en-v1.5",
            dimension=1536,
            model=st_model,
        )


def test_factory_huggingface_missing_dependency_raises_provider_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for mod_name in ("torch", "transformers", "sentence_transformers"):
        monkeypatch.setitem(sys.modules, mod_name, None)

    cfg = Settings(
        _env_file=None,
        llm_provider="huggingface",
        embedding_provider="huggingface",
        embedding_dim=384,
    )
    assert cfg.active_embedding_model() == "sentence-transformers/all-MiniLM-L6-v2"

    with pytest.raises(ProviderError, match="colab"):
        create_llm_provider(cfg)

    with pytest.raises(ProviderError, match="colab"):
        create_embedding_provider(cfg)


def test_sentence_transformer_loads_once_per_worker_and_supports_mps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from repopilot.providers import clear_hf_model_caches, detect_torch_device

    clear_hf_model_caches()
    init_calls: list[tuple[str, str]] = []

    fake_mps_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
        mps=SimpleNamespace(empty_cache=lambda: None, current_allocated_memory=lambda: 0),
    )

    class _FakeSentenceTransformer:
        def __init__(self, model_name: str, *, device: str = "cpu") -> None:
            init_calls.append((model_name, device))
            self._dim = 384

        def get_sentence_embedding_dimension(self) -> int:
            return self._dim

        def encode(
            self,
            texts: list[str],
            *,
            batch_size: int = 32,
            normalize_embeddings: bool = True,
            show_progress_bar: bool = False,
        ) -> list[list[float]]:
            del batch_size, normalize_embeddings, show_progress_bar
            return [[0.1] * self._dim for _ in texts]

    monkeypatch.setitem(sys.modules, "torch", fake_mps_torch)
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=_FakeSentenceTransformer),
    )

    assert detect_torch_device("auto") == "mps"
    e1 = SentenceTransformerEmbeddingProvider(dimension=384, device="auto")
    e2 = SentenceTransformerEmbeddingProvider(dimension=384, device="auto")
    assert e1.device == "mps"
    assert e1.dimension == 384
    assert e1.model_name == "sentence-transformers/all-MiniLM-L6-v2"
    assert init_calls == [("sentence-transformers/all-MiniLM-L6-v2", "mps")]
    assert e2.embed_texts(["def hello(): pass"]).usage.prompt_tokens > 0
    clear_hf_model_caches()
