"""Unit tests for vector search, keyword search, RRF fusion, LLM reranking, and file ranking."""

from __future__ import annotations

import subprocess
from pathlib import Path

from repopilot.config import Settings
from repopilot.db.repository import InMemoryChunkStore
from repopilot.ingestion.pipeline import ingest_repository
from repopilot.providers.fake import FakeEmbeddingProvider, FakeLLMProvider
from repopilot.retrieval.keyword_search import extract_search_terms
from repopilot.retrieval.reranker import aggregate_files, reciprocal_rank_fusion
from repopilot.retrieval.service import RetrievalConfig, retrieve_for_query


def _seed_sample_repo(tmp_path: Path) -> tuple[InMemoryChunkStore, FakeEmbeddingProvider, object]:
    repo_dir = tmp_path / "sample"
    repo_dir.mkdir()
    subprocess.run(["git", "init"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "dev@example.com"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Dev"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )

    (repo_dir / "config_loader.py").write_text(
        "def parse_database_url(raw_url: str) -> str:\n"
        "    if not raw_url:\n"
        "        raise ValueError('Empty database URL')\n"
        "    return raw_url.strip()\n",
        encoding="utf-8",
    )
    (repo_dir / "auth_tokens.py").write_text(
        "class TokenValidator:\n"
        "    def verify_jwt_signature(self, token: str) -> bool:\n"
        "        return token.startswith('jwt_')\n",
        encoding="utf-8",
    )
    (repo_dir / "billing.py").write_text(
        "def calculate_invoice_total(cents: int, tax_rate: float) -> int:\n"
        "    return round(cents * (1.0 + tax_rate))\n",
        encoding="utf-8",
    )

    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo_dir, check=True, capture_output=True)

    store = InMemoryChunkStore()
    embedder = FakeEmbeddingProvider(dimension=64)
    settings = Settings(_env_file=None, embedding_provider="fake", embedding_dim=64)
    res = ingest_repository(str(repo_dir), store=store, embedder=embedder, settings=settings)
    assert res.indexed_commit_id is not None
    return store, embedder, res.indexed_commit_id


def test_extract_search_terms_handles_snake_and_camel_case() -> None:
    terms = extract_search_terms(
        "The TokenValidator.verify_jwt_signature method fails when raw_url is empty"
    )
    assert "tokenvalidator" in terms
    assert "verify_jwt_signature" in terms
    assert "verify" in terms
    assert "jwt" in terms
    assert "the" not in terms
    assert "fails" not in terms


def test_vector_keyword_and_hybrid_retrieval_modes(tmp_path: Path) -> None:
    store, embedder, commit_id = _seed_sample_repo(tmp_path)
    query = "parse_database_url raises ValueError on empty database URL"

    for mode in ("vector", "keyword", "hybrid"):
        res = retrieve_for_query(
            query,
            indexed_commit_id=commit_id,  # type: ignore[arg-type]
            store=store,
            embedder=embedder,
            config=RetrievalConfig(mode=mode, top_k_files=10),  # type: ignore[arg-type]
        )
        assert res.files
        assert res.files[0].file_path == "config_loader.py"


def test_llm_reranker_respects_order_and_falls_back_on_bad_json(tmp_path: Path) -> None:
    store, embedder, commit_id = _seed_sample_repo(tmp_path)
    query = "invoice calculation and jwt verification"

    # Ask fake LLM to promote index 1 ahead of index 0
    llm_promote = FakeLLMProvider(responses=["[1, 0, 2]"])
    baseline = retrieve_for_query(
        query,
        indexed_commit_id=commit_id,  # type: ignore[arg-type]
        store=store,
        embedder=embedder,
        config=RetrievalConfig(mode="hybrid", use_llm_rerank=False),
    )
    reranked = retrieve_for_query(
        query,
        indexed_commit_id=commit_id,  # type: ignore[arg-type]
        store=store,
        embedder=embedder,
        llm=llm_promote,
        config=RetrievalConfig(mode="hybrid", use_llm_rerank=True),
    )
    assert len(llm_promote.calls) == 1
    # Ensure untrusted data wrapping was included in the prompt
    user_prompt = llm_promote.calls[0][1].content
    assert "<untrusted_issue>" in user_prompt
    assert "<untrusted_code" in user_prompt
    assert reranked.chunks[0].chunk.id == baseline.chunks[1].chunk.id
    assert reranked.chunks[0].llm_rank == 1

    # Invalid JSON falls back cleanly to RRF ordering
    llm_bad = FakeLLMProvider(responses=["not valid json"])
    fallback = retrieve_for_query(
        query,
        indexed_commit_id=commit_id,  # type: ignore[arg-type]
        store=store,
        embedder=embedder,
        llm=llm_bad,
        config=RetrievalConfig(mode="hybrid", use_llm_rerank=True),
    )
    assert [c.chunk.id for c in fallback.chunks] == [c.chunk.id for c in baseline.chunks]


def test_rrf_and_file_aggregation_cap_top_k(tmp_path: Path) -> None:
    store, _, commit_id = _seed_sample_repo(tmp_path)
    chunks = store.list_chunks(indexed_commit_id=commit_id)  # type: ignore[arg-type]
    from repopilot.db.repository import ChunkSearchMatch

    v_hits = [
        ChunkSearchMatch(chunk=chunks[0], score=0.9),
        ChunkSearchMatch(chunk=chunks[1], score=0.5),
    ]
    k_hits = [
        ChunkSearchMatch(chunk=chunks[1], score=3.0),
        ChunkSearchMatch(chunk=chunks[2], score=1.0),
    ]

    fused = reciprocal_rank_fusion(v_hits, k_hits, k=60)
    # chunks[1] appears in both lists so it wins RRF
    assert fused[0].chunk.id == chunks[1].id
    assert fused[0].vector_rank == 2
    assert fused[0].keyword_rank == 1

    top_files = aggregate_files(fused, top_k=2)
    assert len(top_files) == 2
