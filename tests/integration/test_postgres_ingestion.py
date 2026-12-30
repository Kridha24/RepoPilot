"""Optional integration tests requiring PostgreSQL with pgvector enabled."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
from sqlalchemy import text

from repopilot.config import Settings
from repopilot.db.engine import create_db_engine, init_db
from repopilot.db.repository import PostgresChunkStore
from repopilot.ingestion.pipeline import ingest_repository
from repopilot.providers.fake import FakeEmbeddingProvider
from repopilot.retrieval.service import RetrievalConfig, retrieve_for_query

_TEST_DB_URL = os.getenv("REPOPILOT_TEST_DATABASE_URL")


@pytest.mark.integration
def test_postgres_chunk_store_roundtrip(tmp_path: Path) -> None:
    if not _TEST_DB_URL:
        pytest.skip("REPOPILOT_TEST_DATABASE_URL is not set.")

    engine = create_db_engine(_TEST_DB_URL)
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"PostgreSQL unavailable: {exc}")

    init_db(engine)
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
    (repo_dir / "calc.py").write_text("def sq(n: int) -> int:\n    return n * n\n")
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo_dir, check=True, capture_output=True)

    result = ingest_repository(
        str(repo_dir),
        store=store,
        embedder=embedder,
        settings=settings,
        force_reindex=True,
    )
    assert result.indexed_commit_id is not None
    stored = store.list_chunks(indexed_commit_id=result.indexed_commit_id)
    assert len(stored) == 1
    assert stored[0].symbol_name == "sq"

    retrieval = retrieve_for_query(
        "sq square function",
        indexed_commit_id=result.indexed_commit_id,
        store=store,
        embedder=embedder,
        config=RetrievalConfig(mode="hybrid", top_k_files=5),
    )
    assert retrieval.files
    assert retrieval.files[0].file_path == "calc.py"
