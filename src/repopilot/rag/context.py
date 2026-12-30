"""Context selection preserving AST function boundaries, surrounding code, and token budgets."""

from __future__ import annotations

from dataclasses import dataclass

from repopilot.db.repository import StoredChunk
from repopilot.retrieval.reranker import RankedChunk


@dataclass(frozen=True, slots=True)
class SelectedContextChunk:
    """Single chunk selected for the RAG prompt context."""

    chunk: StoredChunk
    is_primary: bool
    truncated: bool = False


@dataclass(frozen=True, slots=True)
class ContextSelectionResult:
    """Formatted prompt context and token budget accounting."""

    selected_chunks: list[SelectedContextChunk]
    context_text: str
    tokens_used: int
    tokens_budget: int
    chunks_dropped: int
    primary_chunk_count: int
    surrounding_chunk_count: int


def _estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


def _format_numbered_chunk(
    chunk: StoredChunk,
    *,
    is_primary: bool,
    content_override: str | None = None,
) -> str:
    body = content_override if content_override is not None else chunk.content
    lines = body.splitlines()
    numbered = "\n".join(
        f"L{chunk.start_line + offset}: {line}" for offset, line in enumerate(lines)
    )
    role_tag = "primary_hit" if is_primary else "surrounding_context"
    return (
        f'<untrusted_code file="{chunk.file_path}" symbol="{chunk.symbol_name}" '
        f'type="{chunk.symbol_type}" lines="{chunk.start_line}-{chunk.end_line}" '
        f'role="{role_tag}">\n'
        f"{numbered}\n"
        "</untrusted_code>"
    )


def _trim_to_token_budget(chunk: StoredChunk, *, is_primary: bool, max_tokens: int) -> str | None:
    """Line-aligned fallback trim used only when a single chunk exceeds the whole budget."""
    lines = chunk.content.splitlines()
    kept: list[str] = []
    for line in lines:
        kept.append(line)
        candidate = _format_numbered_chunk(
            chunk,
            is_primary=is_primary,
            content_override="\n".join(kept) + "\n# ... truncated due to context limit ...",
        )
        if _estimate_tokens(candidate) > max_tokens:
            kept.pop()
            break
    if not kept:
        return None
    return _format_numbered_chunk(
        chunk,
        is_primary=is_primary,
        content_override="\n".join(kept) + "\n# ... truncated due to context limit ...",
    )


def build_rag_context(
    ranked_chunks: list[RankedChunk],
    *,
    all_commit_chunks: list[StoredChunk],
    max_context_tokens: int = 3_000,
    max_primary_chunks: int = 8,
    include_surrounding: bool = True,
) -> ContextSelectionResult:
    """Pack top retrieved chunks and adjacent AST siblings inside a dynamic token budget."""
    if not ranked_chunks or max_context_tokens <= 0:
        return ContextSelectionResult(
            selected_chunks=[],
            context_text="",
            tokens_used=0,
            tokens_budget=max_context_tokens,
            chunks_dropped=len(ranked_chunks),
            primary_chunk_count=0,
            surrounding_chunk_count=0,
        )

    by_file: dict[str, list[StoredChunk]] = {}
    for ch in all_commit_chunks:
        by_file.setdefault(ch.file_path, []).append(ch)
    for chunks_in_file in by_file.values():
        chunks_in_file.sort(key=lambda c: (c.start_line, c.end_line))

    index_lookup: dict[tuple[str, int, str], int] = {
        (ch.file_path, ch.start_line, ch.symbol_name): idx
        for chunks_in_file in by_file.values()
        for idx, ch in enumerate(chunks_in_file)
    }

    ordered_candidates: list[tuple[StoredChunk, bool]] = []
    seen_keys: set[tuple[str, int, str]] = set()

    for rc in ranked_chunks[:max_primary_chunks]:
        ch = rc.chunk
        key = (ch.file_path, ch.start_line, ch.symbol_name)
        if key not in seen_keys:
            seen_keys.add(key)
            ordered_candidates.append((ch, True))

        if not include_surrounding:
            continue

        file_list = by_file.get(ch.file_path, [])
        pos = index_lookup.get(key)
        if pos is None:
            continue

        # Include class header if this is a split class method, plus immediate AST neighbors.
        if "." in ch.symbol_name and ch.symbol_type == "method":
            class_prefix = ch.symbol_name.split(".", 1)[0] + ".<header>"
            for candidate in file_list:
                ck = (candidate.file_path, candidate.start_line, candidate.symbol_name)
                if candidate.symbol_name == class_prefix and ck not in seen_keys:
                    seen_keys.add(ck)
                    ordered_candidates.append((candidate, False))

        for neighbor_idx in (pos - 1, pos + 1):
            if 0 <= neighbor_idx < len(file_list):
                neighbor = file_list[neighbor_idx]
                nk = (neighbor.file_path, neighbor.start_line, neighbor.symbol_name)
                if nk not in seen_keys:
                    seen_keys.add(nk)
                    ordered_candidates.append((neighbor, False))

    blocks: list[str] = []
    selected: list[SelectedContextChunk] = []
    tokens_used = 0
    chunks_dropped = 0

    for ch, is_primary in ordered_candidates:
        block = _format_numbered_chunk(ch, is_primary=is_primary)
        block_tokens = _estimate_tokens(block)

        if tokens_used + block_tokens <= max_context_tokens:
            blocks.append(block)
            selected.append(SelectedContextChunk(chunk=ch, is_primary=is_primary, truncated=False))
            tokens_used += block_tokens
        elif not selected and is_primary:
            # Ensure at least one primary hit fits safely when oversized.
            trimmed = _trim_to_token_budget(ch, is_primary=True, max_tokens=max_context_tokens)
            if trimmed is not None:
                blocks.append(trimmed)
                selected.append(SelectedContextChunk(chunk=ch, is_primary=True, truncated=True))
                tokens_used += _estimate_tokens(trimmed)
            else:
                chunks_dropped += 1
        else:
            chunks_dropped += 1

    return ContextSelectionResult(
        selected_chunks=selected,
        context_text="\n\n".join(blocks),
        tokens_used=tokens_used,
        tokens_budget=max_context_tokens,
        chunks_dropped=chunks_dropped,
        primary_chunk_count=sum(1 for item in selected if item.is_primary),
        surrounding_chunk_count=sum(1 for item in selected if not item.is_primary),
    )
