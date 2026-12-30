"""Keyword extraction and Postgres full-text search over code chunks."""

from __future__ import annotations

import re
import uuid

from repopilot.db.repository import ChunkSearchMatch, ChunkStore

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CAMEL_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\b)")

_STOPWORDS: frozenset[str] = frozenset(
    {
        "about",
        "after",
        "also",
        "and",
        "any",
        "are",
        "because",
        "been",
        "before",
        "being",
        "bug",
        "but",
        "can",
        "code",
        "could",
        "did",
        "does",
        "doing",
        "done",
        "error",
        "expected",
        "fail",
        "failed",
        "failing",
        "fails",
        "file",
        "files",
        "fix",
        "for",
        "from",
        "getting",
        "had",
        "has",
        "have",
        "here",
        "how",
        "into",
        "issue",
        "just",
        "like",
        "line",
        "lines",
        "make",
        "may",
        "might",
        "more",
        "not",
        "now",
        "only",
        "other",
        "out",
        "over",
        "please",
        "problem",
        "repo",
        "return",
        "returns",
        "same",
        "see",
        "should",
        "some",
        "something",
        "still",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "unable",
        "use",
        "used",
        "using",
        "very",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "why",
        "will",
        "with",
        "work",
        "working",
        "works",
        "would",
    }
)


def extract_search_terms(query_text: str, *, max_terms: int = 25) -> list[str]:
    """Extract clean code-aware search terms from issue title and body."""
    ordered: list[str] = []
    seen: set[str] = set()

    def add_term(token: str) -> None:
        norm = token.lower().strip("_")
        if len(norm) < 2 or norm in _STOPWORDS or norm in seen:
            return
        seen.add(norm)
        ordered.append(norm)

    for raw in _IDENT_RE.findall(query_text):
        add_term(raw)
        if "_" in raw:
            for part in raw.split("_"):
                add_term(part)
        for camel_part in _CAMEL_RE.findall(raw):
            add_term(camel_part)
        if len(ordered) >= max_terms:
            break

    return ordered[:max_terms]


def search_by_keywords(
    *,
    store: ChunkStore,
    indexed_commit_id: uuid.UUID,
    query_text: str,
    limit: int = 30,
) -> list[ChunkSearchMatch]:
    """Extract keyword terms from `query_text` and run full-text search."""
    if not query_text.strip() or limit <= 0:
        return []
    terms = extract_search_terms(query_text)
    if not terms:
        return []
    return store.keyword_search(
        indexed_commit_id=indexed_commit_id,
        terms=terms,
        limit=limit,
    )
