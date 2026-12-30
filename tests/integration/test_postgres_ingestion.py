"""Integration tests requiring PostgreSQL with pgvector enabled."""

from __future__ import annotations

import os
import subprocess
import uuid
from pathlib import Path

import pytest
from sqlalchemy import text

from repopilot.config import Settings
from repopilot.db.engine import EmbeddingDimensionMismatchError, create_db_engine, init_db
from repopilot.db.rag_store import PostgresRAGStore, RagMessageRecord
from repopilot.db.repository import CodeChunkInput, PostgresChunkStore
from repopilot.db.run_store import CitationRecord, PostgresRunStore, RunDetailRecord
from repopilot.ingestion.pipeline import ingest_repository
from repopilot.providers.fake import FakeEmbeddingProvider, FakeLLMProvider
from repopilot.rag.service import RepositoryRAGService
from repopilot.retrieval.service import RetrievalConfig, retrieve_for_query

_TEST_DB_URL = os.getenv("REPOPILOT_TEST_DATABASE_URL")


@pytest.mark.integration
def test_postgres_chunk_store_roundtrip(tmp_path: Path) -> None:
    if not _TEST_DB_URL:
        if os.getenv("CI") or os.getenv("REPOPILOT_REQUIRE_INTEGRATION"):
            pytest.fail(
                "REPOPILOT_TEST_DATABASE_URL must be set when "
                "CI/REPOPILOT_REQUIRE_INTEGRATION is enabled."
            )
        pytest.skip("REPOPILOT_TEST_DATABASE_URL is not set.")

    engine = create_db_engine(_TEST_DB_URL)
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:  # pragma: no cover - environment dependent
        if os.getenv("CI") or os.getenv("REPOPILOT_REQUIRE_INTEGRATION"):
            pytest.fail(f"Required PostgreSQL integration DB unreachable: {exc}")
        pytest.skip(f"PostgreSQL unavailable: {exc}")

    # 1. Verify extension initialization order + schema + HNSW/GIN indexes
    init_db(engine)
    with engine.connect() as conn:
        ext_name = conn.execute(
            text("SELECT extname FROM pg_extension WHERE extname = 'vector'")
        ).scalar()
        assert ext_name == "vector"

        tables = {
            row[0]
            for row in conn.execute(
                text("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
            ).all()
        }
        assert {
            "repositories",
            "indexed_commits",
            "code_chunks",
            "agent_runs",
            "agent_steps",
            "schema_migrations",
            "rag_conversations",
            "rag_messages",
        }.issubset(tables)

        indexes = {
            row[0]
            for row in conn.execute(
                text("SELECT indexname FROM pg_indexes WHERE tablename = 'code_chunks'")
            ).all()
        }
        assert "ix_code_chunks_fts_gin" in indexes
        assert "ix_code_chunks_embedding_hnsw" in indexes
        assert "uq_code_chunks_commit_span" in indexes

    store = PostgresChunkStore(engine)
    settings = Settings(_env_file=None, embedding_provider="fake")
    embedder = FakeEmbeddingProvider(dimension=settings.embedding_dim)

    repo_dir = tmp_path / "pg_repo"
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
    uid = uuid.uuid4().hex[:8]
    (repo_dir / "calc.py").write_text(
        f"def square_number(n: int) -> int:\n    # run {uid}\n    return n * n\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo_dir, check=True, capture_output=True)
    sha1 = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo_dir, check=True, capture_output=True, text=True
    ).stdout.strip()

    # 2. Initial ingestion
    res1 = ingest_repository(
        str(repo_dir),
        store=store,
        embedder=embedder,
        commit_sha=sha1,
        settings=settings,
        force_reindex=True,
    )
    assert res1.indexed_commit_id is not None
    stored = store.list_chunks(indexed_commit_id=res1.indexed_commit_id)
    assert len(stored) == 1
    assert stored[0].symbol_name == "square_number"

    # 3. Commit-level cache hit skips re-indexing
    res1_cached = ingest_repository(
        str(repo_dir),
        store=store,
        embedder=embedder,
        commit_sha=sha1,
        settings=settings,
    )
    assert res1_cached.already_indexed is True
    assert res1_cached.chunks_created == 0

    # 4. Second commit reuses unchanged chunk embedding via content_hash
    (repo_dir / "greeter.py").write_text(
        f"def greet_{uid}(user: str) -> str:\n    return f'Hello {{user}} {uid}'\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "add greet"], cwd=repo_dir, check=True, capture_output=True
    )
    res2 = ingest_repository(
        str(repo_dir),
        store=store,
        embedder=embedder,
        settings=settings,
        force_reindex=True,
    )
    assert res2.indexed_commit_id is not None
    assert res2.chunks_created == 2
    assert res2.chunks_reused == 1

    # 5. Direct vector_search, keyword_search, and hybrid retrieval
    q_vec = embedder.embed_texts(["square_number multiplication"]).vectors[0]
    vec_hits = store.vector_search(
        indexed_commit_id=res2.indexed_commit_id,
        query_vector=q_vec,
        limit=5,
    )
    assert vec_hits and vec_hits[0].chunk.file_path == "calc.py"

    kw_hits = store.keyword_search(
        indexed_commit_id=res2.indexed_commit_id,
        terms=["square_number"],
        limit=5,
    )
    assert kw_hits and kw_hits[0].chunk.file_path == "calc.py"

    hybrid = retrieve_for_query(
        "square_number function",
        indexed_commit_id=res2.indexed_commit_id,
        store=store,
        embedder=embedder,
        config=RetrievalConfig(mode="hybrid", top_k_files=5),
    )
    assert hybrid.files and hybrid.files[0].file_path == "calc.py"

    # 6. PostgresRunStore persistence
    run_store = PostgresRunStore(engine)
    run_id = str(uuid.uuid4())
    run_store.create_run(
        RunDetailRecord(
            run_id=run_id,
            status="queued",
            issue_url="https://github.com/acme/pg_repo/issues/1",
        )
    )
    run_store.save_run(
        RunDetailRecord(
            run_id=run_id,
            status="succeeded",
            issue_url="https://github.com/acme/pg_repo/issues/1",
            issue_title="square_number bug",
            commit_sha=res2.commit_sha,
            citations=[CitationRecord(file_path="calc.py", start_line=1, end_line=2, reason="bug")],
            tests_passed=True,
            steps=[{"step_index": 1, "node_name": "understand_issue", "duration_ms": 5.0}],
        )
    )
    loaded = run_store.get_run(run_id)
    assert loaded is not None
    assert loaded.status == "succeeded"
    assert len(loaded.steps) == 1
    assert any(r.run_id == run_id for r in run_store.list_runs(limit=10))

    # 7. Dimension mismatch fails safely without corrupting existing data
    with pytest.raises(EmbeddingDimensionMismatchError):
        init_db(engine, embedding_dim=settings.embedding_dim + 1)

    # 8. Duplicate span prevention, RAG Q&A against Postgres, RagStore, and cascade DELETE
    assert res2.indexed_commit_id is not None
    chunks = store.list_chunks(indexed_commit_id=res2.indexed_commit_id)
    dup_input = CodeChunkInput(
        file_path=chunks[0].file_path,
        symbol_name=chunks[0].symbol_name,
        symbol_type=chunks[0].symbol_type,
        start_line=chunks[0].start_line,
        end_line=chunks[0].end_line,
        content=chunks[0].content,
        content_hash=chunks[0].content_hash,
        token_count=chunks[0].token_count,
        embedding=chunks[0].embedding,
    )
    assert store.save_chunks(indexed_commit_id=res2.indexed_commit_id, chunks=[dup_input]) == 0

    rag_store = PostgresRAGStore(engine)
    rag_store.set_repository_status(
        repo_id=str(res2.repo_id),
        status="ready",
        commit_sha=res2.commit_sha,
        files_indexed=res2.files_indexed,
        chunks_count=res2.chunks_created,
        metrics={"parse_ms": res2.parse_ms, "total_ms": res2.total_ms},
    )
    status_rec = rag_store.get_repository_status(str(res2.repo_id))
    assert status_rec is not None and status_rec.status == "ready"

    rag_llm = FakeLLMProvider(
        responses=[
            (
                '{"answer": "square_number computes n * n in calc.py.", '
                '"insufficient_evidence": false, '
                '"citations": [{"file_path": "calc.py", "symbol_name": "square_number", '
                '"start_line": 1, "end_line": 3, "reason": "Multiplication"}]}'
            )
        ]
    )
    rag_service = RepositoryRAGService(store=store, embedder=embedder, llm=rag_llm)
    qa_res = rag_service.ask(repo_id=str(res2.repo_id), question="What does square_number do?")
    assert qa_res.citations and qa_res.citations[0].file_path == "calc.py"

    conv = rag_store.get_or_create_conversation(
        repo_id=str(res2.repo_id),
        commit_sha=res2.commit_sha,
    )
    rag_store.append_message(
        repo_id=str(res2.repo_id),
        conversation_id=conv.conversation_id,
        message=RagMessageRecord(
            message_id=str(uuid.uuid4()),
            role="assistant",
            content=qa_res.answer,
            citations=qa_res.citations,
        ),
    )
    assert len(rag_store.list_conversations(str(res2.repo_id))) == 1

    # Cascade DELETE cleans up repo, indexed_commits, chunks, and conversations
    assert rag_store.delete_repository(str(res2.repo_id)) is True
    assert rag_store.get_repository_status(str(res2.repo_id)) is None
    assert rag_store.list_conversations(str(res2.repo_id)) == []
