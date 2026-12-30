"""Evaluation dataset schema and JSONL persistence (without PR text leakage)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class EvalCase:
    """Single benchmark case pairing an issue with its pre-fix commit and changed `.py` files.

    Intentionally excludes PR title, PR body, PR comments, and PR diff to prevent data leakage.
    """

    repo_owner: str
    repo_name: str
    issue_number: int
    issue_title: str
    issue_body: str
    pr_number: int
    base_commit_sha: str
    gold_files: list[str]

    @property
    def case_id(self) -> str:
        """Unique identifier `<owner>/<repo>#<issue_number>`."""
        return f"{self.repo_owner}/{self.repo_name}#{self.issue_number}"

    @property
    def repo_url(self) -> str:
        """Canonical HTTPS repository URL."""
        return f"https://github.com/{self.repo_owner}/{self.repo_name}"

    def query_text(self) -> str:
        """Return ONLY issue title and body as retrieval input."""
        parts = [self.issue_title.strip()]
        if self.issue_body.strip():
            parts.append(self.issue_body.strip())
        return "\n\n".join(parts)


def save_eval_cases(cases: list[EvalCase], path: Path) -> None:
    """Write evaluation cases to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for case in cases:
            fh.write(json.dumps(asdict(case), ensure_ascii=False) + "\n")


def load_eval_cases(path: Path) -> list[EvalCase]:
    """Load evaluation cases from a JSONL file."""
    cases: list[EvalCase] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            data = json.loads(stripped)
            if not isinstance(data, dict):
                raise ValueError(f"Expected JSON object on line {line_no} of {path}")
            cases.append(
                EvalCase(
                    repo_owner=str(data["repo_owner"]),
                    repo_name=str(data["repo_name"]),
                    issue_number=int(data["issue_number"]),
                    issue_title=str(data["issue_title"]),
                    issue_body=str(data.get("issue_body") or ""),
                    pr_number=int(data["pr_number"]),
                    base_commit_sha=str(data["base_commit_sha"]),
                    gold_files=[str(p) for p in data["gold_files"]],
                )
            )
    return cases
