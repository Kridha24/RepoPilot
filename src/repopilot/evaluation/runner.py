"""Evaluation runner comparing multiple retrieval setups on pre-fix commits."""

from __future__ import annotations

import resource
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from repopilot.config import Settings, get_settings
from repopilot.db.repository import ChunkStore
from repopilot.evaluation.dataset import EvalCase
from repopilot.evaluation.metrics import (
    CaseEvalResult,
    SetupEvalSummary,
    recall_at_k,
    reciprocal_rank,
    summarize_setup,
)
from repopilot.ingestion.git_client import GitRepoInfo
from repopilot.ingestion.pipeline import ingest_repository
from repopilot.providers.base import EmbeddingProvider, LLMProvider
from repopilot.retrieval.service import RetrievalConfig, retrieve_for_query


@dataclass(frozen=True, slots=True)
class EvalSetup:
    """Named retrieval configuration to benchmark."""

    name: str
    config: RetrievalConfig


@dataclass(frozen=True, slots=True)
class EvalReport:
    """Complete evaluation results across all compared setups."""

    summaries: list[SetupEvalSummary]
    embedder_model: str
    llm_model: str | None
    is_simulated: bool = True
    indexing_time_seconds: float = 0.0
    indexing_tokens: int = 0
    chunks_created: int = 0
    chunks_reused: int = 0
    cache_hit_rate: float = 0.0
    peak_memory_mb: float = 0.0


def default_eval_setups(*, include_llm_rerank: bool = False) -> list[EvalSetup]:
    """Return the default retrieval setups (>= 3) for evaluation comparison."""
    setups = [
        EvalSetup(
            name="keyword_only",
            config=RetrievalConfig(mode="keyword", top_k_files=10),
        ),
        EvalSetup(
            name="vector_only",
            config=RetrievalConfig(mode="vector", top_k_files=10),
        ),
        EvalSetup(
            name="hybrid_rrf",
            config=RetrievalConfig(
                mode="hybrid",
                vector_weight=1.0,
                keyword_weight=1.0,
                top_k_files=10,
            ),
        ),
        EvalSetup(
            name="hybrid_rrf_kw_boost",
            config=RetrievalConfig(
                mode="hybrid",
                vector_weight=0.7,
                keyword_weight=1.3,
                top_k_files=10,
            ),
        ),
    ]
    if include_llm_rerank:
        setups.append(
            EvalSetup(
                name="hybrid_rrf_llm_rerank",
                config=RetrievalConfig(
                    mode="hybrid",
                    use_llm_rerank=True,
                    top_k_files=10,
                ),
            )
        )
    return setups


def _ensure_local_mirror(
    repo_owner: str,
    repo_name: str,
    repo_url: str,
    cache_root: Path,
) -> Path:
    """Clone a GitHub repo once into `cache_root` so multiple commits share one clone."""
    mirror_dir = cache_root / f"{repo_owner}__{repo_name}"
    if mirror_dir.exists():
        return mirror_dir
    subprocess.run(
        [
            "git",
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "core.symlinks=false",
            "clone",
            "--no-tags",
            repo_url,
            str(mirror_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return mirror_dir


def _index_case_commit(
    case: EvalCase,
    *,
    store: ChunkStore,
    embedder: EmbeddingProvider,
    repo_source: str,
    settings: Settings,
) -> tuple[uuid.UUID, int, int, int]:
    """Return `(indexed_commit_id, chunks_created, chunks_reused, embedding_tokens)`."""
    repo_info = GitRepoInfo(
        owner=case.repo_owner,
        name=case.repo_name,
        clone_url=case.repo_url,
    )
    repo_id = store.get_or_create_repository(
        owner=repo_info.owner,
        name=repo_info.name,
        url=repo_info.clone_url,
    )
    existing_id = store.get_indexed_commit_id(
        repo_id=repo_id,
        commit_sha=case.base_commit_sha,
        embedding_model=embedder.model_name,
    )
    if existing_id is not None:
        existing_chunks = store.list_chunks(indexed_commit_id=existing_id)
        return existing_id, 0, len(existing_chunks), 0

    ingest_res = ingest_repository(
        repo_source,
        store=store,
        embedder=embedder,
        commit_sha=case.base_commit_sha,
        settings=settings,
        repo_identity=repo_info,
    )
    commit_id = ingest_res.indexed_commit_id or store.get_indexed_commit_id(
        repo_id=repo_id,
        commit_sha=ingest_res.commit_sha,
        embedding_model=embedder.model_name,
    )
    if commit_id is None:
        raise RuntimeError(f"Failed to index {case.case_id} @ {case.base_commit_sha}")
    return (
        commit_id,
        ingest_res.chunks_created,
        ingest_res.chunks_reused,
        ingest_res.embedding_tokens,
    )


def _peak_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports KiB.
    divisor = (1024 * 1024) if sys.platform == "darwin" else 1024
    return round(usage / divisor, 2)


def run_evaluation(
    cases: list[EvalCase],
    *,
    setups: list[EvalSetup] | None = None,
    store: ChunkStore,
    embedder: EmbeddingProvider,
    llm: LLMProvider | None = None,
    repo_sources: dict[tuple[str, str], str] | None = None,
    repo_cache_dir: Path | None = None,
    settings: Settings | None = None,
) -> EvalReport:
    """Index each case's pre-fix commit and benchmark multiple retrieval setups."""
    cfg_settings = settings or get_settings()
    active_setups = setups or default_eval_setups(include_llm_rerank=llm is not None)

    tmp_cache: Path | None = None
    if repo_cache_dir is None:
        tmp_cache = Path(tempfile.mkdtemp(prefix="repopilot_eval_cache_"))
        cache_root = tmp_cache
    else:
        repo_cache_dir.mkdir(parents=True, exist_ok=True)
        cache_root = repo_cache_dir

    try:
        # 1. Index every case's pre-fix base commit once (cached by SHA + content_hash).
        idx_started = time.perf_counter()
        commit_ids: dict[str, uuid.UUID] = {}
        total_created = 0
        total_reused = 0
        total_idx_tokens = 0

        for case in cases:
            repo_key = (case.repo_owner, case.repo_name)
            if repo_sources and repo_key in repo_sources:
                source = repo_sources[repo_key]
            else:
                mirror = _ensure_local_mirror(
                    case.repo_owner,
                    case.repo_name,
                    case.repo_url,
                    cache_root,
                )
                source = str(mirror)

            cid, created, reused, idx_tok = _index_case_commit(
                case,
                store=store,
                embedder=embedder,
                repo_source=source,
                settings=cfg_settings,
            )
            commit_ids[case.case_id] = cid
            total_created += created
            total_reused += reused
            total_idx_tokens += idx_tok

        indexing_seconds = time.perf_counter() - idx_started
        total_chunks_seen = total_created + total_reused
        cache_hit_rate = (total_reused / total_chunks_seen) if total_chunks_seen > 0 else 0.0

        # 2. Evaluate each setup using ONLY issue title + body (zero PR text).
        summaries: list[SetupEvalSummary] = []
        for setup in active_setups:
            case_results: list[CaseEvalResult] = []
            for case in cases:
                started = time.perf_counter()
                res = retrieve_for_query(
                    case.query_text(),
                    indexed_commit_id=commit_ids[case.case_id],
                    store=store,
                    embedder=embedder,
                    llm=llm,
                    config=setup.config,
                )
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                predicted = [f.file_path for f in res.files]
                case_results.append(
                    CaseEvalResult(
                        case_id=case.case_id,
                        predicted_files=predicted,
                        gold_files=case.gold_files,
                        recall_at_5=recall_at_k(predicted, case.gold_files, 5),
                        recall_at_10=recall_at_k(predicted, case.gold_files, 10),
                        reciprocal_rank=reciprocal_rank(predicted, case.gold_files),
                        latency_ms=elapsed_ms,
                        tokens_used=res.usage.total_tokens,
                    )
                )
            summaries.append(summarize_setup(setup.name, case_results))

        is_simulated = embedder.model_name.startswith("fake")
        return EvalReport(
            summaries=summaries,
            embedder_model=embedder.model_name,
            llm_model=llm.model_name if llm is not None else None,
            is_simulated=is_simulated,
            indexing_time_seconds=round(indexing_seconds, 2),
            indexing_tokens=total_idx_tokens,
            chunks_created=total_created,
            chunks_reused=total_reused,
            cache_hit_rate=round(cache_hit_rate, 4),
            peak_memory_mb=_peak_rss_mb(),
        )
    finally:
        if tmp_cache is not None:
            shutil.rmtree(tmp_cache, ignore_errors=True)
