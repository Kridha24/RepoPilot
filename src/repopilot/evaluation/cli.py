"""CLI for collecting evaluation cases and benchmarking retrieval setups."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from repopilot.config import get_settings
from repopilot.db.engine import create_db_engine, init_db
from repopilot.db.repository import InMemoryChunkStore, PostgresChunkStore
from repopilot.evaluation.collector import collect_eval_cases_from_repo
from repopilot.evaluation.dataset import EvalCase, load_eval_cases, save_eval_cases
from repopilot.evaluation.metrics import format_comparison_markdown
from repopilot.evaluation.runner import default_eval_setups, run_evaluation
from repopilot.providers.factory import create_embedding_provider, create_llm_provider
from repopilot.providers.fake import FakeEmbeddingProvider, FakeLLMProvider


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RepoPilot Phase 3 retrieval evaluation CLI.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    collect_p = subparsers.add_parser(
        "collect",
        help="Collect closed issues + merged PRs from GitHub repos.",
    )
    collect_p.add_argument(
        "--repos",
        nargs="+",
        required=True,
        help="Repositories in owner/name format (e.g., pallets/click encode/httpx).",
    )
    collect_p.add_argument(
        "--target",
        type=int,
        default=30,
        help="Total cases to collect across repos (default: 30).",
    )
    collect_p.add_argument(
        "--output",
        type=Path,
        default=Path("data/eval/eval_cases.jsonl"),
        help="Output JSONL path.",
    )

    run_p = subparsers.add_parser(
        "run",
        help="Run retrieval evaluation across >= 3 setups on a JSONL dataset.",
    )
    run_p.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/eval/eval_cases.jsonl"),
        help="Input JSONL dataset path.",
    )
    run_p.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/eval/repos"),
        help="Directory to cache cloned git mirrors.",
    )
    run_p.add_argument(
        "--dry-run",
        action="store_true",
        help="Use InMemoryChunkStore and FakeEmbeddingProvider (no DB or API keys).",
    )
    run_p.add_argument(
        "--llm-rerank",
        action="store_true",
        help="Include an LLM-reranked setup in the comparison.",
    )
    return parser


def _cmd_collect(args: argparse.Namespace) -> int:
    settings = get_settings()
    token = settings.github_token.get_secret_value()
    all_cases: list[EvalCase] = []
    per_repo_target = max(1, (args.target + len(args.repos) - 1) // len(args.repos))

    for slug in args.repos:
        if len(all_cases) >= args.target:
            break
        if "/" not in slug:
            raise ValueError(f"Expected owner/repo format, got: {slug}")
        owner, repo = slug.split("/", 1)
        remaining = args.target - len(all_cases)
        want = min(remaining, per_repo_target if len(args.repos) > 1 else args.target)
        # Allow spilling over if an earlier repo yielded fewer cases
        if slug == args.repos[-1]:
            want = remaining
        found = collect_eval_cases_from_repo(
            owner,
            repo,
            target_count=want,
            github_token=token,
        )
        print(f"Collected {len(found)} cases from {owner}/{repo}")
        all_cases.extend(found)

    save_eval_cases(all_cases[: args.target], args.output)
    print(f"Saved {min(len(all_cases), args.target)} total cases to {args.output}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    settings = get_settings()
    cases = load_eval_cases(args.dataset)
    if not cases:
        print(f"No evaluation cases found in {args.dataset}")
        return 1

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

    setups = default_eval_setups(include_llm_rerank=args.llm_rerank)
    report = run_evaluation(
        cases,
        setups=setups,
        store=store,
        embedder=embedder,
        llm=llm,
        repo_cache_dir=args.cache_dir,
        settings=settings,
    )
    mode_label = "SIMULATED" if report.is_simulated else "REAL"
    print(
        f"Mode: {mode_label} | Embedder: {report.embedder_model} | "
        f"LLM: {report.llm_model or 'none'} | "
        f"IndexTime: {report.indexing_time_seconds:.2f}s | "
        f"IndexTokens: {report.indexing_tokens} | "
        f"CacheHitRate: {report.cache_hit_rate:.1%} | "
        f"PeakMem: {report.peak_memory_mb:.2f} MB"
    )
    print(format_comparison_markdown(report.summaries))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "collect":
        return _cmd_collect(args)
    if args.command == "run":
        return _cmd_run(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
