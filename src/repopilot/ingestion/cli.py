"""CLI entrypoint for ingesting a GitHub or local Python repository."""

from __future__ import annotations

import argparse
import sys

from repopilot.config import get_settings
from repopilot.db.engine import create_db_engine, init_db
from repopilot.db.repository import InMemoryChunkStore, PostgresChunkStore
from repopilot.ingestion.pipeline import ingest_repository
from repopilot.providers.factory import create_embedding_provider
from repopilot.providers.fake import FakeEmbeddingProvider


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ingest a Python repository into RepoPilot.")
    parser.add_argument("repo_url", help="Public GitHub repo URL or local git repo path.")
    parser.add_argument("--commit", dest="commit_sha", default=None, help="Commit SHA to checkout.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-index even if the commit is already indexed.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Use FakeEmbeddingProvider and InMemoryChunkStore (no DB or API calls).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = get_settings()

    if args.dry_run:
        store = InMemoryChunkStore()
        embedder = FakeEmbeddingProvider(dimension=settings.embedding_dim)
    else:
        engine = create_db_engine(settings.database_url)
        init_db(engine)
        store = PostgresChunkStore(engine)
        embedder = create_embedding_provider(settings)

    result = ingest_repository(
        args.repo_url,
        store=store,
        embedder=embedder,
        commit_sha=args.commit_sha,
        settings=settings,
        force_reindex=args.force,
    )
    print(
        f"Repo {result.owner}/{result.name} @ {result.commit_sha[:12]} | "
        f"already_indexed={result.already_indexed} | "
        f"files={result.files_indexed}/{result.files_scanned} | "
        f"chunks={result.chunks_created} (reused={result.chunks_reused}) | "
        f"tokens={result.embedding_tokens}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
