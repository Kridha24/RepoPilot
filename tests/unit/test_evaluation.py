"""Unit tests for Phase 3 evaluation dataset, metrics, collector, and runner."""

from __future__ import annotations

import subprocess
from pathlib import Path

import httpx
import pytest

from repopilot.config import Settings
from repopilot.db.repository import InMemoryChunkStore
from repopilot.evaluation.collector import (
    collect_eval_cases_from_repo,
    extract_linked_issue_numbers,
)
from repopilot.evaluation.dataset import EvalCase, load_eval_cases, save_eval_cases
from repopilot.evaluation.metrics import (
    CaseEvalResult,
    format_comparison_markdown,
    recall_at_k,
    reciprocal_rank,
    summarize_setup,
)
from repopilot.evaluation.runner import default_eval_setups, run_evaluation
from repopilot.providers.fake import FakeEmbeddingProvider, FakeLLMProvider


def test_eval_dataset_roundtrip_and_no_pr_text(tmp_path: Path) -> None:
    case = EvalCase(
        repo_owner="acme",
        repo_name="demo",
        issue_number=12,
        issue_title="Bug in parser",
        issue_body="Fails when input is empty",
        pr_number=15,
        base_commit_sha="a" * 40,
        gold_files=["src/parser.py"],
    )
    out = tmp_path / "cases.jsonl"
    save_eval_cases([case], out)
    loaded = load_eval_cases(out)
    assert loaded == [case]
    assert loaded[0].query_text() == "Bug in parser\n\nFails when input is empty"


def test_ir_metrics_recall_and_mrr() -> None:
    gold = ["a.py", "b.py"]
    pred = ["x.py", "a.py", "y.py", "z.py", "w.py", "b.py"]
    assert recall_at_k(pred, gold, 5) == pytest.approx(0.5)
    assert recall_at_k(pred, gold, 10) == pytest.approx(1.0)
    assert reciprocal_rank(pred, gold) == pytest.approx(0.5)
    assert reciprocal_rank(["x.py", "y.py"], gold) == 0.0

    summary = summarize_setup(
        "hybrid_rrf",
        [
            CaseEvalResult(
                case_id="acme/demo#1",
                predicted_files=pred,
                gold_files=gold,
                recall_at_5=0.5,
                recall_at_10=1.0,
                reciprocal_rank=0.5,
                latency_ms=10.0,
                tokens_used=20,
            )
        ],
    )
    md = format_comparison_markdown([summary])
    assert "`hybrid_rrf`" in md
    assert "0.500" in md
    assert "1.000" in md


def test_extract_linked_issue_numbers() -> None:
    assert extract_linked_issue_numbers("Fixes #42 and resolves #99") == [42, 99]
    assert extract_linked_issue_numbers("Closed #7; fixes #7 again") == [7]
    assert extract_linked_issue_numbers("No issue link here") == []


def _git(repo_dir: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=repo_dir,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def test_collector_uses_parent_commit_before_fix_and_excludes_pr_text(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    _git(repo_dir, "init")
    _git(repo_dir, "config", "user.email", "dev@example.com")
    _git(repo_dir, "config", "user.name", "Dev")

    (repo_dir / "auth.py").write_text(
        "def verify_token(tok: str) -> bool:\n    return tok == 'ok'\n",
        encoding="utf-8",
    )
    (repo_dir / "math_ops.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n",
        encoding="utf-8",
    )
    _git(repo_dir, "add", ".")
    _git(repo_dir, "commit", "-m", "base state")
    base_sha = _git(repo_dir, "rev-parse", "HEAD")

    # Simulate fix PR modifying auth.py and adding a brand-new helper file
    (repo_dir / "auth.py").write_text(
        "def verify_token(tok: str) -> bool:\n    return bool(tok) and tok.startswith('ok')\n",
        encoding="utf-8",
    )
    (repo_dir / "new_file.py").write_text("NEW = 1\n", encoding="utf-8")
    _git(repo_dir, "add", ".")
    _git(repo_dir, "commit", "-m", "fix token check")
    merge_sha = _git(repo_dir, "rev-parse", "HEAD")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/repos/acme/demo/pulls":
            page = request.url.params.get("page", "1")
            if page != "1":
                return httpx.Response(200, json=[])
            return httpx.Response(
                200,
                json=[
                    {
                        "number": 101,
                        "title": "SECRET_PR_TEXT_DO_NOT_LEAK",
                        "body": "Fixes #55. PR_BODY_SECRET",
                        "merged_at": "2026-01-01T00:00:00Z",
                        "merge_commit_sha": merge_sha,
                    }
                ],
            )
        if request.url.path == "/repos/acme/demo/issues/55":
            return httpx.Response(
                200,
                json={
                    "number": 55,
                    "state": "closed",
                    "title": "verify_token crashes on empty string",
                    "body": "Calling verify_token('') returns wrong result.",
                },
            )
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    cases = collect_eval_cases_from_repo(
        "acme",
        "demo",
        target_count=5,
        client=client,
        repo_dir=repo_dir,
    )
    assert len(cases) == 1
    case = cases[0]
    assert case.base_commit_sha == base_sha
    assert case.gold_files == ["auth.py"]  # new_file.py excluded because absent at base_sha
    assert "SECRET_PR_TEXT_DO_NOT_LEAK" not in case.query_text()
    assert "PR_BODY_SECRET" not in case.query_text()

    # Run >= 3 setups via run_evaluation
    store = InMemoryChunkStore()
    embedder = FakeEmbeddingProvider(dimension=32)
    llm = FakeLLMProvider(responses=["[0, 1]"])
    settings = Settings(_env_file=None, embedding_provider="fake", embedding_dim=32)

    report = run_evaluation(
        cases,
        setups=default_eval_setups(include_llm_rerank=True),
        store=store,
        embedder=embedder,
        llm=llm,
        repo_sources={("acme", "demo"): str(repo_dir)},
        settings=settings,
    )
    assert len(report.summaries) == 5
    assert report.is_simulated is True
    assert report.indexing_time_seconds >= 0.0
    assert report.peak_memory_mb > 0.0
    for summary in report.summaries:
        assert summary.num_cases == 1
        assert summary.recall_at_5 == pytest.approx(1.0)
        assert summary.recall_at_10 == pytest.approx(1.0)
        assert summary.mrr == pytest.approx(1.0)
        assert summary.p50_latency_ms >= 0.0
        assert summary.p95_latency_ms >= summary.p50_latency_ms
