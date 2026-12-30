"""Evaluation dataset collection, metrics, and multi-setup retrieval runner."""

from repopilot.evaluation.collector import (
    CollectorError,
    collect_eval_cases_from_repo,
    extract_linked_issue_numbers,
)
from repopilot.evaluation.dataset import EvalCase, load_eval_cases, save_eval_cases
from repopilot.evaluation.metrics import (
    CaseEvalResult,
    SetupEvalSummary,
    format_comparison_markdown,
    recall_at_k,
    reciprocal_rank,
    summarize_setup,
)
from repopilot.evaluation.runner import (
    EvalReport,
    EvalSetup,
    default_eval_setups,
    run_evaluation,
)

__all__ = [
    "CaseEvalResult",
    "CollectorError",
    "EvalCase",
    "EvalReport",
    "EvalSetup",
    "SetupEvalSummary",
    "collect_eval_cases_from_repo",
    "default_eval_setups",
    "extract_linked_issue_numbers",
    "format_comparison_markdown",
    "load_eval_cases",
    "recall_at_k",
    "reciprocal_rank",
    "run_evaluation",
    "save_eval_cases",
    "summarize_setup",
]
