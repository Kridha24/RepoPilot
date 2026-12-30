"""Repository ingestion package: git cloning, filtering, AST chunking, and embedding."""

from repopilot.ingestion.chunker import CodeChunkDraft, chunk_python_file
from repopilot.ingestion.filters import (
    SkipReason,
    evaluate_file,
    is_binary_bytes,
    is_secret_path,
    redact_secrets,
)
from repopilot.ingestion.git_client import GitRepoInfo, clone_and_checkout, parse_repo_url
from repopilot.ingestion.pipeline import IngestionResult, ingest_repository

__all__ = [
    "CodeChunkDraft",
    "GitRepoInfo",
    "IngestionResult",
    "SkipReason",
    "chunk_python_file",
    "clone_and_checkout",
    "evaluate_file",
    "ingest_repository",
    "is_binary_bytes",
    "is_secret_path",
    "parse_repo_url",
    "redact_secrets",
]
