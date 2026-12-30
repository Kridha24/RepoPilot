"""CLI entrypoint: GitHub issue URL -> top 10 candidate files."""

from __future__ import annotations

import argparse
import sys

from repopilot.config import get_settings
from repopilot.db.engine import create_db_engine, init_db
from repopilot.db.repository import InMemoryChunkStore, PostgresChunkStore
from repopilot.providers.factory import create_embedding_provider, create_llm_provider
from repopilot.providers.fake import FakeEmbeddingProvider, FakeLLMProvider
from repopilot.retrieval.service import RetrievalConfig, retrieve_for_issue_url


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Find the top candidate files for a GitHub issue.")
    parser.add_argument("issue_url", help="Public GitHub issue URL.")
    parser.add_argument("--commit", dest="commit_sha", default=None, help="Target commit SHA.")
    parser.add_argument(
        "--repo-path",
        dest="repo_source",
        default=None,
        help="Optional local repo directory override instead of cloning from GitHub.",
    )
    parser.add_argument(
        "--mode",
        choices=["hybrid", "vector", "keyword"],
        default="hybrid",
        help="Retrieval mode (default: hybrid).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of files to return (default: 10).",
    )
    parser.add_argument(
        "--llm-rerank",
        action="store_true",
        help="Apply LLM reranking on top of RRF candidates.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Use FakeEmbeddingProvider, FakeLLMProvider, and InMemoryChunkStore.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = get_settings()

    if args.dry_run:
        store = InMemoryChunkStore()
        embedder = FakeEmbeddingProvider(dimension=settings.embedding_dim)
        llm = FakeLLMProvider() if args.llm_rerank else None
    else:
        engine = create_db_engine(settings.database_url)
        init_db(engine)
        store = PostgresChunkStore(engine)
        embedder = create_embedding_provider(settings)
        llm = create_llm_provider(settings) if args.llm_rerank else None

    config = RetrievalConfig(
        mode=args.mode,
        use_llm_rerank=args.llm_rerank,
        top_k_files=args.top_k,
    )
    result = retrieve_for_issue_url(
        args.issue_url,
        store=store,
        embedder=embedder,
        llm=llm,
        commit_sha=args.commit_sha,
        repo_source=args.repo_source,
        settings=settings,
        config=config,
    )

    print(
        f"Issue #{result.issue.number}: {result.issue.title} "
        f"({result.issue.owner}/{result.issue.repo} @ {result.commit_sha[:12]})"
    )
    print(f"Top {len(result.retrieval.files)} files (mode={args.mode}):")
    for rank, candidate in enumerate(result.retrieval.files, start=1):
        print(
            f"{rank:2d}. {candidate.file_path} "
            f"(score={candidate.score:.4f}, symbol={candidate.best_symbol}, "
            f"lines={candidate.start_line}-{candidate.end_line}, "
            f"chunks={candidate.matched_chunks})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
