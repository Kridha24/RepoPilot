"""Hugging Face Transformers and Sentence-Transformers adapters (CUDA, Apple MPS, CPU)."""

from __future__ import annotations

import gc
import importlib
import threading
from typing import Any

from repopilot.providers.base import (
    ChatMessage,
    EmbeddingResult,
    LLMResponse,
    ProviderError,
    TokenUsage,
)

DEFAULT_HF_FALLBACK_MODELS: tuple[str, ...] = (
    "Qwen/Qwen2.5-Coder-7B-Instruct",
    "Qwen/Qwen2.5-Coder-3B-Instruct",
    "Qwen/Qwen2.5-Coder-1.5B-Instruct",
)

_CACHE_LOCK = threading.Lock()
_LLM_MODEL_CACHE: dict[tuple[str, str, bool], tuple[str, Any, Any]] = {}
_EMBEDDER_MODEL_CACHE: dict[tuple[str, str], Any] = {}


def clear_hf_model_caches() -> None:
    """Clear worker-level cached Hugging Face LLM and embedding model instances."""
    with _CACHE_LOCK:
        _LLM_MODEL_CACHE.clear()
        _EMBEDDER_MODEL_CACHE.clear()
    _clear_accelerator_cache()


def _optional_import(module_name: str) -> Any:
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        raise ProviderError(
            f"Optional dependency '{module_name}' is required for HuggingFace/ML inference. "
            "Install extras with `pip install 'repopilot[local-ml]'` or `repopilot[colab]`."
        ) from exc


def _is_oom_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return (
        "out of memory" in msg
        or "cuda error: out of memory" in msg
        or "mps backend out of memory" in msg
    )


def _clear_accelerator_cache() -> None:
    gc.collect()
    try:
        torch = importlib.import_module("torch")
        if hasattr(torch, "cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        mps_mod = getattr(getattr(torch, "backends", None), "mps", None)
        if mps_mod is not None and mps_mod.is_available() and hasattr(torch, "mps"):
            empty_mps = getattr(torch.mps, "empty_cache", None)
            if callable(empty_mps):
                empty_mps()
    except ImportError:
        pass


def detect_torch_device(preferred: str = "auto") -> str:
    """Resolve runtime compute device (`cuda`, `mps`, or `cpu`) safely."""
    choice = (preferred or "auto").strip().lower()
    if choice in {"cuda", "mps", "cpu"}:
        return choice

    torch = _optional_import("torch")
    if hasattr(torch, "cuda") and torch.cuda.is_available():
        return "cuda"
    backends = getattr(torch, "backends", None)
    mps = getattr(backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


class HuggingFaceLLMProvider:
    """Hardware-aware Hugging Face LLM adapter supporting CUDA (4-bit), Apple MPS, and CPU."""

    def __init__(
        self,
        *,
        model_name: str = "Qwen/Qwen2.5-Coder-7B-Instruct",
        load_in_4bit: bool = True,
        device: str = "auto",
        fallback_models: tuple[str, ...] = DEFAULT_HF_FALLBACK_MODELS,
        model: Any | None = None,
        tokenizer: Any | None = None,
        cache_model: bool = True,
    ) -> None:
        self.load_in_4bit = load_in_4bit
        self.last_gpu_memory_mb: float = 0.0

        if model is not None and tokenizer is not None:
            self.model_name = model_name
            self.device = "cpu" if device == "auto" else device
            self._model = model
            self._tokenizer = tokenizer
            return

        resolved_device = detect_torch_device(device)
        self.device = resolved_device
        # 4-bit bitsandbytes quantization applies to CUDA GPUs; never require it on MPS/CPU.
        use_4bit = bool(load_in_4bit and resolved_device == "cuda")
        cache_key = (model_name, resolved_device, use_4bit)

        if cache_model:
            with _CACHE_LOCK:
                cached = _LLM_MODEL_CACHE.get(cache_key)
            if cached is not None:
                self.model_name, self._model, self._tokenizer = cached
                return

        candidates = [model_name, *(m for m in fallback_models if m != model_name)]
        last_exc: Exception | None = None
        for candidate in candidates:
            try:
                loaded_model, loaded_tok = self._load_model_and_tokenizer(
                    candidate,
                    device=resolved_device,
                    use_4bit=use_4bit,
                )
                self.model_name = candidate
                self._model = loaded_model
                self._tokenizer = loaded_tok
                if cache_model:
                    with _CACHE_LOCK:
                        _LLM_MODEL_CACHE[cache_key] = (
                            self.model_name,
                            self._model,
                            self._tokenizer,
                        )
                return
            except ProviderError:
                raise
            except Exception as exc:
                last_exc = exc
                _clear_accelerator_cache()
                if not _is_oom_error(exc):
                    raise ProviderError(
                        f"Failed to load Hugging Face model '{candidate}': {exc}"
                    ) from exc

        raise ProviderError(
            f"Unable to load any Hugging Face model due to OOM ({candidates}): {last_exc}"
        )

    def _load_model_and_tokenizer(
        self,
        model_name: str,
        *,
        device: str,
        use_4bit: bool,
    ) -> tuple[Any, Any]:
        torch = _optional_import("torch")
        transformers = _optional_import("transformers")

        tokenizer = transformers.AutoTokenizer.from_pretrained(model_name)
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token_id = tokenizer.eos_token_id

        kwargs: dict[str, Any] = {}
        if device == "cuda":
            kwargs["device_map"] = "auto"
            if use_4bit:
                try:
                    _optional_import("bitsandbytes")
                    kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_compute_dtype=torch.float16,
                        bnb_4bit_use_double_quant=True,
                    )
                except ProviderError:
                    kwargs["torch_dtype"] = torch.float16
            else:
                kwargs["torch_dtype"] = torch.float16
        elif device == "mps":
            kwargs["torch_dtype"] = torch.float16
        else:
            kwargs["torch_dtype"] = torch.float32

        model = transformers.AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        if device in {"mps", "cpu"} and hasattr(model, "to"):
            model = model.to(device)
        model.eval()
        return model, tokenizer

    def _format_messages(self, messages: list[ChatMessage]) -> str:
        raw = [{"role": m.role, "content": m.content} for m in messages]
        if hasattr(self._tokenizer, "apply_chat_template"):
            return str(
                self._tokenizer.apply_chat_template(
                    raw,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        return "\n".join(f"{m.role.upper()}: {m.content}" for m in messages) + "\nASSISTANT:"

    def complete(
        self,
        messages: list[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        torch = _optional_import("torch")
        prompt_text = self._format_messages(messages)

        attempts = (max_tokens, max(256, max_tokens // 2))
        last_exc: Exception | None = None
        for token_budget in attempts:
            try:
                has_cuda = hasattr(torch, "cuda") and torch.cuda.is_available()
                if has_cuda:
                    torch.cuda.reset_peak_memory_stats()

                encoded = self._tokenizer(prompt_text, return_tensors="pt")
                if hasattr(self._model, "device"):
                    encoded = {k: v.to(self._model.device) for k, v in encoded.items()}

                prompt_tokens = int(encoded["input_ids"].shape[-1])
                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": token_budget,
                    "do_sample": temperature > 0.0,
                    "pad_token_id": getattr(self._tokenizer, "pad_token_id", None),
                }
                if temperature > 0.0:
                    gen_kwargs["temperature"] = temperature

                with torch.no_grad():
                    output_ids = self._model.generate(**encoded, **gen_kwargs)

                new_ids = output_ids[0][prompt_tokens:]
                completion_tokens = int(len(new_ids))
                content = str(self._tokenizer.decode(new_ids, skip_special_tokens=True)).strip()

                if has_cuda:
                    self.last_gpu_memory_mb = round(
                        torch.cuda.max_memory_allocated() / (1024.0 * 1024.0),
                        2,
                    )
                elif self.device == "mps" and hasattr(torch, "mps"):
                    alloc_fn = getattr(torch.mps, "current_allocated_memory", None)
                    if callable(alloc_fn):
                        self.last_gpu_memory_mb = round(float(alloc_fn()) / (1024.0 * 1024.0), 2)

                return LLMResponse(
                    content=content,
                    model=self.model_name,
                    usage=TokenUsage(
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        cost_usd=0.0,
                    ),
                )
            except Exception as exc:
                last_exc = exc
                _clear_accelerator_cache()
                if not _is_oom_error(exc):
                    raise ProviderError(f"HuggingFace generation failed: {exc}") from exc

        raise ProviderError(f"HuggingFace generation exhausted memory: {last_exc}")


class SentenceTransformerEmbeddingProvider:
    """Semantic embeddings via `sentence-transformers` (CUDA/MPS/CPU, cached once per worker)."""

    def __init__(
        self,
        *,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        dimension: int | None = None,
        batch_size: int = 32,
        device: str | None = None,
        model: Any | None = None,
        cache_model: bool = True,
    ) -> None:
        self.model_name = model_name
        self.batch_size = max(1, batch_size)

        if model is not None:
            self.device = device or "cpu"
            self._model = model
        else:
            st_mod = _optional_import("sentence_transformers")
            resolved_device = detect_torch_device(device or "auto")
            self.device = resolved_device
            cache_key = (model_name, resolved_device)

            loaded_model: Any | None = None
            if cache_model:
                with _CACHE_LOCK:
                    loaded_model = _EMBEDDER_MODEL_CACHE.get(cache_key)

            if loaded_model is None:
                loaded_model = st_mod.SentenceTransformer(model_name, device=resolved_device)
                if cache_model:
                    with _CACHE_LOCK:
                        _EMBEDDER_MODEL_CACHE[cache_key] = loaded_model

            self._model = loaded_model

        detected_dim = int(self._model.get_sentence_embedding_dimension())
        if dimension is not None and dimension != detected_dim:
            raise ProviderError(
                f"Embedding dimension mismatch for '{model_name}': "
                f"configured {dimension}, model outputs {detected_dim}."
            )
        self.dimension = detected_dim

    def embed_texts(self, texts: list[str]) -> EmbeddingResult:
        if not texts:
            return EmbeddingResult(vectors=[], model=self.model_name)

        cur_batch = self.batch_size
        while cur_batch >= 1:
            try:
                raw = self._model.encode(
                    texts,
                    batch_size=cur_batch,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                vectors = [[float(x) for x in row] for row in raw]
                prompt_tokens = sum(max(1, len(t.split())) for t in texts)
                return EmbeddingResult(
                    vectors=vectors,
                    model=self.model_name,
                    usage=TokenUsage(prompt_tokens=prompt_tokens, cost_usd=0.0),
                )
            except Exception as exc:
                _clear_accelerator_cache()
                if _is_oom_error(exc) and cur_batch > 1:
                    cur_batch = max(1, cur_batch // 2)
                    continue
                raise ProviderError(f"SentenceTransformer embedding failed: {exc}") from exc

        raise ProviderError("SentenceTransformer embedding failed after OOM batch backoff.")
