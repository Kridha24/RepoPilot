"""End-to-end repository ingestion pipeline with batching, progress, and timing metrics."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from repopilot.config import Settings, get_settings
from repopilot.db.repository import ChunkStore, CodeChunkInput
from repopilot.ingestion.chunker import CodeChunkDraft, chunk_python_file, extract_imports
from repopilot.ingestion.filters import evaluate_file, is_in_ignored_dir
from repopilot.ingestion.git_client import GitRepoInfo, clone_and_checkout, parse_repo_url
from repopilot.metrics import get_process_memory_mb
from repopilot.providers.base import EmbeddingProvider, estimate_cost_usd


@dataclass(frozen=True, slots=True)
class IngestionResult:
    """Summary and performance metrics of a repository ingestion run."""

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
    imports_extracted: int = 0
    embedding_tokens: int = 0
    embedding_cost_usd: float = 0.0
    already_indexed: bool = False
    clone_ms: float = 0.0
    parse_ms: float = 0.0
    embed_ms: float = 0.0
    total_ms: float = 0.0
    peak_memory_mb: float = 0.0

    @property
    def cache_hit_rate(self) -> float:
        """Fraction of indexed chunks whose embeddings were reused from cache."""
        if self.already_indexed:
            return 1.0
        if self.chunks_created <= 0:
            return 0.0
        return round(self.chunks_reused / self.chunks_created, 4)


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


def _read_head_sha(repo_dir: Path) -> str:
    proc = subprocess.run(
        ["git", "-c", "core.hooksPath=/dev/null", "rev-parse", "HEAD"],
        cwd=repo_dir,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _emit_progress(
    on_progress: Callable[[str, int, int], None] | None,
    stage: str,
    done: int,
    total: int,
) -> None:
    if on_progress is not None:
        on_progress(stage, done, total)


def ingest_repository(
    repo_url: str,
    *,
    store: ChunkStore,
    embedder: EmbeddingProvider,
    commit_sha: str | None = None,
    settings: Settings | None = None,
    force_reindex: bool = False,
    repo_identity: GitRepoInfo | None = None,
    local_repo_dir: Path | None = None,
    embedding_batch_size: int | None = None,
    on_progress: Callable[[str, int, int], None] | None = None,
) -> IngestionResult:
    """Clone a repository at a commit, filter files, chunk with tree-sitter, embed, and store."""
    overall_start = time.perf_counter()
    cfg = settings or get_settings()
    batch_size = max(1, embedding_batch_size or cfg.hf_embedding_batch_size)
    repo_info = repo_identity or parse_repo_url(repo_url)
    repo_id = store.get_or_create_repository(
        owner=repo_info.owner,
        name=repo_info.name,
        url=repo_info.clone_url,
    )

    # Check index cache before cloning when commit_sha is already known.
    if (
        commit_sha is not None
        and not force_reindex
        and store.is_commit_indexed(
            repo_id=repo_id,
            commit_sha=commit_sha,
            embedding_model=embedder.model_name,
        )
    ):
        existing_id = store.get_indexed_commit_id(
            repo_id=repo_id,
            commit_sha=commit_sha,
            embedding_model=embedder.model_name,
        )
        return IngestionResult(
            repo_id=repo_id,
            indexed_commit_id=existing_id,
            owner=repo_info.owner,
            name=repo_info.name,
            commit_sha=commit_sha,
            already_indexed=True,
            total_ms=round((time.perf_counter() - overall_start) * 1000.0, 2),
            peak_memory_mb=get_process_memory_mb(),
        )

    tmp_dir: Path | None = None
    indexed_commit_id: uuid.UUID | None = None

    try:
        clone_start = time.perf_counter()
        _emit_progress(on_progress, "cloning", 0, 1)
        if local_repo_dir is not None:
            clone_dir = local_repo_dir
            resolved_sha = commit_sha or _read_head_sha(clone_dir)
        else:
            tmp_dir = Path(tempfile.mkdtemp(prefix="repopilot_ingest_"))
            clone_dir = tmp_dir / "repo"
            source_info = parse_repo_url(repo_url)
            resolved_sha = clone_and_checkout(source_info, clone_dir, commit_sha=commit_sha)
        clone_ms = round((time.perf_counter() - clone_start) * 1000.0, 2)
        _emit_progress(on_progress, "cloning", 1, 1)

        if not force_reindex and store.is_commit_indexed(
            repo_id=repo_id,
            commit_sha=resolved_sha,
            embedding_model=embedder.model_name,
        ):
            existing_id = store.get_indexed_commit_id(
                repo_id=repo_id,
                commit_sha=resolved_sha,
                embedding_model=embedder.model_name,
            )
            return IngestionResult(
                repo_id=repo_id,
                indexed_commit_id=existing_id,
                owner=repo_info.owner,
                name=repo_info.name,
                commit_sha=resolved_sha,
                already_indexed=True,
                clone_ms=clone_ms,
                total_ms=round((time.perf_counter() - overall_start) * 1000.0, 2),
                peak_memory_mb=get_process_memory_mb(),
            )

        indexed_commit_id = store.begin_commit_index(
            repo_id=repo_id,
            commit_sha=resolved_sha,
            embedding_model=embedder.model_name,
            embedding_dim=embedder.dimension,
        )

        parse_start = time.perf_counter()
        candidate_files = _iter_candidate_files(clone_dir)
        total_files = len(candidate_files)
        drafts: list[CodeChunkDraft] = []
        skip_reasons: dict[str, int] = {}
        files_scanned = 0
        files_indexed = 0
        files_skipped = 0
        imports_extracted = 0

        for idx, rel_path in enumerate(candidate_files, start=1):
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
                _emit_progress(on_progress, "parsing", idx, total_files)
                continue

            imports_extracted += len(extract_imports(decision.text))
            file_chunks = chunk_python_file(
                rel_path.as_posix(),
                decision.text,
                max_chunk_chars=cfg.max_chunk_chars,
                max_chunks_per_file=cfg.max_chunks_per_file,
            )
            if file_chunks:
                files_indexed += 1
                drafts.extend(file_chunks)
            _emit_progress(on_progress, "parsing", idx, total_files)

        parse_ms = round((time.perf_counter() - parse_start) * 1000.0, 2)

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

        embed_start = time.perf_counter()
        embedding_tokens = 0
        embedding_cost_usd = 0.0
        total_missing = len(missing_texts)
        if total_missing > 0:
            for start in range(0, total_missing, batch_size):
                batch_texts = missing_texts[start : start + batch_size]
                batch_hashes = missing_hashes[start : start + batch_size]
                emb_result = embedder.embed_texts(batch_texts)
                embedding_tokens += emb_result.usage.prompt_tokens
                embedding_cost_usd = round(
                    embedding_cost_usd + estimate_cost_usd(embedder.model_name, emb_result.usage),
                    8,
                )
                for content_hash, vector in zip(batch_hashes, emb_result.vectors, strict=True):
                    cached_vectors[content_hash] = vector
                _emit_progress(
                    on_progress,
                    "embedding",
                    min(start + len(batch_texts), total_missing),
                    total_missing,
                )
        embed_ms = round((time.perf_counter() - embed_start) * 1000.0, 2)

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

        _emit_progress(on_progress, "storing", 0, len(chunk_inputs))
        saved_count = store.save_chunks(indexed_commit_id=indexed_commit_id, chunks=chunk_inputs)
        _emit_progress(on_progress, "storing", saved_count, len(chunk_inputs))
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
            imports_extracted=imports_extracted,
            embedding_tokens=embedding_tokens,
            embedding_cost_usd=embedding_cost_usd,
            clone_ms=clone_ms,
            parse_ms=parse_ms,
            embed_ms=embed_ms,
            total_ms=round((time.perf_counter() - overall_start) * 1000.0, 2),
            peak_memory_mb=get_process_memory_mb(),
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
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)
