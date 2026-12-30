"""Citation verification against actual indexed repository files and line spans."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath

from repopilot.db.rag_store import RagCitationRecord
from repopilot.db.repository import StoredChunk


@dataclass(frozen=True, slots=True)
class CitationValidationResult:
    """Validated citations filtered against indexed chunks."""

    valid_citations: list[RagCitationRecord]
    rejected_count: int


def _normalize_repo_path(path_value: str) -> str | None:
    cleaned = path_value.strip().replace("\\", "/")
    if not cleaned or cleaned.startswith("/"):
        return None
    parts = PurePosixPath(cleaned).parts
    if ".." in parts:
        return None
    return PurePosixPath(cleaned).as_posix()


def validate_citations(
    raw_citations: list[object],
    *,
    commit_chunks: list[StoredChunk],
) -> CitationValidationResult:
    """Validate LLM-supplied citations against indexed chunks of the target commit."""
    by_file: dict[str, list[StoredChunk]] = {}
    for ch in commit_chunks:
        by_file.setdefault(ch.file_path, []).append(ch)

    valid: list[RagCitationRecord] = []
    seen_keys: set[tuple[str, int, int]] = set()
    rejected = 0

    for item in raw_citations:
        if not isinstance(item, dict):
            rejected += 1
            continue

        norm_path = _normalize_repo_path(str(item.get("file_path", "")))
        if not norm_path or norm_path not in by_file:
            rejected += 1
            continue

        try:
            start_line = int(item.get("start_line", 0))
            end_line = int(item.get("end_line", start_line))
        except (TypeError, ValueError):
            rejected += 1
            continue

        if start_line < 1 or end_line < start_line:
            rejected += 1
            continue

        file_chunks = by_file[norm_path]
        max_indexed_line = max(c.end_line for c in file_chunks)
        if start_line > max_indexed_line:
            rejected += 1
            continue

        overlapping = [
            c for c in file_chunks if c.start_line <= end_line and c.end_line >= start_line
        ]
        if not overlapping:
            rejected += 1
            continue

        # Clamp end_line safely if slightly past indexed chunk end inside the file
        clamped_end = min(end_line, max(c.end_line for c in overlapping))
        dedup_key = (norm_path, start_line, clamped_end)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        symbol_name = str(item.get("symbol_name", "")).strip() or overlapping[0].symbol_name
        reason = str(item.get("reason", "")).strip()
        valid.append(
            RagCitationRecord(
                file_path=norm_path,
                symbol_name=symbol_name,
                start_line=start_line,
                end_line=clamped_end,
                reason=reason,
            )
        )

    return CitationValidationResult(valid_citations=valid, rejected_count=rejected)
