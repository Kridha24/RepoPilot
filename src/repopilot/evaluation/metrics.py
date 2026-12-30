"""IR evaluation metrics: Recall@K, MRR, latency percentiles, and resource stats."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CaseEvalResult:
    """Evaluation scores for a single issue under one retrieval setup."""

    case_id: str
    predicted_files: list[str]
    gold_files: list[str]
    recall_at_5: float
    recall_at_10: float
    reciprocal_rank: float
    latency_ms: float = 0.0
    tokens_used: int = 0


@dataclass(frozen=True, slots=True)
class SetupEvalSummary:
    """Aggregated evaluation metrics for one retrieval setup."""

    setup_name: str
    num_cases: int
    recall_at_5: float
    recall_at_10: float
    mrr: float
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    total_tokens: int
    case_results: list[CaseEvalResult]


def percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile in `[0, 100]`."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def recall_at_k(predicted_files: list[str], gold_files: list[str], k: int) -> float:
    """Fraction of `gold_files` appearing in the top-`k` `predicted_files`."""
    if k <= 0:
        raise ValueError("k must be positive.")
    gold_set = set(gold_files)
    if not gold_set:
        return 0.0
    top_k = set(predicted_files[:k])
    return len(top_k & gold_set) / len(gold_set)


def reciprocal_rank(predicted_files: list[str], gold_files: list[str]) -> float:
    """1 / rank of the first gold file in `predicted_files` (1-based), or 0.0."""
    gold_set = set(gold_files)
    if not gold_set:
        return 0.0
    for rank, file_path in enumerate(predicted_files, start=1):
        if file_path in gold_set:
            return 1.0 / rank
    return 0.0


def summarize_setup(setup_name: str, case_results: list[CaseEvalResult]) -> SetupEvalSummary:
    """Compute macro-averaged Recall@5, Recall@10, MRR, and latency percentiles."""
    n = len(case_results)
    if n == 0:
        return SetupEvalSummary(
            setup_name=setup_name,
            num_cases=0,
            recall_at_5=0.0,
            recall_at_10=0.0,
            mrr=0.0,
            avg_latency_ms=0.0,
            p50_latency_ms=0.0,
            p95_latency_ms=0.0,
            total_tokens=0,
            case_results=[],
        )
    latencies = [r.latency_ms for r in case_results]
    return SetupEvalSummary(
        setup_name=setup_name,
        num_cases=n,
        recall_at_5=sum(r.recall_at_5 for r in case_results) / n,
        recall_at_10=sum(r.recall_at_10 for r in case_results) / n,
        mrr=sum(r.reciprocal_rank for r in case_results) / n,
        avg_latency_ms=sum(latencies) / n,
        p50_latency_ms=percentile(latencies, 50.0),
        p95_latency_ms=percentile(latencies, 95.0),
        total_tokens=sum(r.tokens_used for r in case_results),
        case_results=case_results,
    )


def format_comparison_markdown(summaries: list[SetupEvalSummary]) -> str:
    """Render a clean Markdown comparison table for multiple retrieval setups."""
    lines = [
        "| Setup | Cases | Recall@5 | Recall@10 | MRR | P50 (ms) | P95 (ms) | Tokens |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in summaries:
        lines.append(
            f"| `{s.setup_name}` | {s.num_cases} | {s.recall_at_5:.3f} | "
            f"{s.recall_at_10:.3f} | {s.mrr:.3f} | {s.p50_latency_ms:.1f} | "
            f"{s.p95_latency_ms:.1f} | {s.total_tokens} |"
        )
    return "\n".join(lines)
