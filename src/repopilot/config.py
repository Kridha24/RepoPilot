"""Application configuration loaded from environment variables and `.env`."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ProviderKind = Literal["hosted", "ollama", "huggingface", "fake"]


class Settings(BaseSettings):
    """Typed configuration for RepoPilot.

    All secrets are loaded from `.env` or process environment variables
    and wrapped in `SecretStr` where appropriate so they are never logged.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = Field(
        default="postgresql+psycopg://repopilot:repopilot@localhost:5432/repopilot",
        description="SQLAlchemy PostgreSQL connection string.",
    )

    llm_provider: ProviderKind = Field(default="hosted")
    embedding_provider: ProviderKind = Field(default="hosted")

    hosted_api_base_url: str = Field(default="https://api.openai.com/v1")
    hosted_api_key: SecretStr = Field(default=SecretStr(""))
    hosted_llm_model: str = Field(default="gpt-4o-mini")
    hosted_embedding_model: str = Field(default="text-embedding-3-small")

    ollama_base_url: str = Field(default="http://localhost:11434")
    ollama_llm_model: str = Field(default="qwen2.5-coder:7b")
    ollama_embedding_model: str = Field(default="nomic-embed-text")

    hf_llm_model: str = Field(default="Qwen/Qwen2.5-Coder-7B-Instruct")
    hf_embedding_model: str = Field(default="sentence-transformers/all-MiniLM-L6-v2")
    hf_embedding_batch_size: int = Field(default=32, ge=1, le=512)
    hf_device: str = Field(default="auto")
    hf_load_in_4bit: bool = Field(default=True)

    rag_max_context_tokens: int = Field(default=3_000, ge=256, le=32_768)
    rag_top_k_chunks: int = Field(default=8, ge=1, le=30)

    embedding_dim: int = Field(default=1536, ge=1, le=4096)

    max_run_cost_usd: float = Field(default=0.50, gt=0.0)
    max_file_bytes: int = Field(default=204_800, gt=0)
    max_chunk_chars: int = Field(default=3_000, gt=100)
    max_chunks_per_file: int = Field(default=200, gt=0)

    github_token: SecretStr = Field(default=SecretStr(""))

    # Production API settings
    api_auth_key: SecretStr = Field(default=SecretStr(""))
    require_auth: bool = Field(default=False)
    rate_limit_requests: int = Field(default=10, ge=1)
    rate_limit_window_seconds: int = Field(default=60, ge=1)
    job_queue_max_size: int = Field(default=32, ge=1)
    job_worker_count: int = Field(default=2, ge=1, le=16)
    log_level: str = Field(default="INFO")
    log_json: bool = Field(default=True)

    def active_embedding_model(self) -> str:
        """Return the configured embedding model identifier for the active provider."""
        if self.embedding_provider == "ollama":
            return self.ollama_embedding_model
        if self.embedding_provider == "huggingface":
            return self.hf_embedding_model
        if self.embedding_provider == "fake":
            return "fake-embedding"
        return self.hosted_embedding_model


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
