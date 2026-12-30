"""End-to-end repository ingestion pipeline."""

from __future__ import annotations

import shutil
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from repopilot.config import Settings, get_settings
from repopilot.db.repository import ChunkStore, CodeChunkInput
from repopilot.ingestion.chunker import CodeChunkDraft, chunk_python_file
from repopilot.ingestion.filters import evaluate_file, is_in_ignored_dir
from repopilot.ingestion.git_client import clone_and_checkout, parse_repo_url
from repopilot.providers.base import EmbeddingProvider


@dataclass(frozen=True, slots=True)
class IngestionResult:
    """Summary of a repository ingestion run."""

    repo_id: uuid.UUID
    indexed_commit_id: uuid.UUID | None
    owner: str
    name: str
    commit_sha: str
    files_scanned: int = 0
    files_indexed: int = 0
    files_skipped: int = 0
    skip_reasons: dict[str, int] = field(default_factory=dict)
    chunks_created: int = 0
    chunks_reused: int = 0
    embedding_tokens: int = 0
    already_indexed: bool = False


def _iter_candidate_files(repo_root: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(repo_root.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        rel = path.relative_to(repo_root)
        if is_in_ignored_dir(rel):
            continue
        files.append(rel)
    return files


def ingest_repository(
    repo_url: str,
    *,
    store: ChunkStore,
    embedder: EmbeddingProvider,
    commit_sha: str | None = None,
    settings: Settings | None = None,
    force_reindex: bool = False,
) -> IngestionResult:
    """Clone a repository at a commit, filter files, chunk with tree-sitter, embed, and store."""
    cfg = settings or get_settings()
    repo_info = parse_repo_url(repo_url)
    repo_id = store.get_or_create_repository(
        owner=repo_info.owner,
        name=repo_info.name,
        url=repo_info.clone_url,
    )

    tmp_dir = Path(tempfile.mkdtemp(prefix="repopilot_ingest_"))
    clone_dir = tmp_dir / "repo"
    indexed_commit_id: uuid.UUID | None = None

    try:
        resolved_sha = clone_and_checkout(repo_info, clone_dir, commit_sha=commit_sha)

        if not force_reindex and store.is_commit_indexed(
            repo_id=repo_id,
            commit_sha=resolved_sha,
            embedding_model=embedder.model_name,
        ):
            return IngestionResult(
                repo_id=repo_id,
                indexed_commit_id=None,
                owner=repo_info.owner,
                name=repo_info.name,
                commit_sha=resolved_sha,
                already_indexed=True,
            )

        indexed_commit_id = store.begin_commit_index(
            repo_id=repo_id,
            commit_sha=resolved_sha,
            embedding_model=embedder.model_name,
            embedding_dim=embedder.dimension,
        )

        drafts: list[CodeChunkDraft] = []
        skip_reasons: dict[str, int] = {}
        files_scanned = 0
        files_indexed = 0
        files_skipped = 0

        for rel_path in _iter_candidate_files(clone_dir):
            files_scanned += 1
            raw_bytes = (clone_dir / rel_path).read_bytes()
            decision = evaluate_file(
                rel_path,
                raw_bytes,
                max_file_bytes=cfg.max_file_bytes,
            )
            if not decision.include or decision.text is None:
                files_skipped += 1
                reason_key = decision.reason or "unknown"
                skip_reasons[reason_key] = skip_reasons.get(reason_key, 0) + 1
                continue

            file_chunks = chunk_python_file(
                rel_path.as_posix(),
                decision.text,
                max_chunk_chars=cfg.max_chunk_chars,
                max_chunks_per_file=cfg.max_chunks_per_file,
            )
            if file_chunks:
                files_indexed += 1
                drafts.extend(file_chunks)

        cached_vectors = store.find_cached_embeddings(
            content_hashes=[d.content_hash for d in drafts],
            embedding_model=embedder.model_name,
            embedding_dim=embedder.dimension,
        )

        missing_texts: list[str] = []
        missing_hashes: list[str] = []
        seen_missing: set[str] = set()
        for d in drafts:
            if d.content_hash not in cached_vectors and d.content_hash not in seen_missing:
                seen_missing.add(d.content_hash)
                missing_hashes.append(d.content_hash)
                missing_texts.append(f"File: {d.file_path}\nSymbol: {d.symbol_name}\n\n{d.content}")

        embedding_tokens = 0
        if missing_texts:
            emb_result = embedder.embed_texts(missing_texts)
            embedding_tokens = emb_result.usage.prompt_tokens
            for content_hash, vector in zip(missing_hashes, emb_result.vectors, strict=True):
                cached_vectors[content_hash] = vector

        chunk_inputs = [
            CodeChunkInput(
                file_path=d.file_path,
                symbol_name=d.symbol_name,
                symbol_type=d.symbol_type,
                start_line=d.start_line,
                end_line=d.end_line,
                content=d.content,
                content_hash=d.content_hash,
                token_count=d.token_count,
                embedding=cached_vectors[d.content_hash],
            )
            for d in drafts
        ]

        saved_count = store.save_chunks(indexed_commit_id=indexed_commit_id, chunks=chunk_inputs)
        store.mark_commit_status(
            indexed_commit_id=indexed_commit_id,
            status="ready",
            chunk_count=saved_count,
        )

        reused_count = sum(1 for d in drafts if d.content_hash not in seen_missing)
        return IngestionResult(
            repo_id=repo_id,
            indexed_commit_id=indexed_commit_id,
            owner=repo_info.owner,
            name=repo_info.name,
            commit_sha=resolved_sha,
            files_scanned=files_scanned,
            files_indexed=files_indexed,
            files_skipped=files_skipped,
            skip_reasons=skip_reasons,
            chunks_created=saved_count,
            chunks_reused=reused_count,
            embedding_tokens=embedding_tokens,
        )
    except Exception:
        if indexed_commit_id is not None:
            store.mark_commit_status(
                indexed_commit_id=indexed_commit_id,
                status="failed",
                chunk_count=0,
            )
        raise
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
