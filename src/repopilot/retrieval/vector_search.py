"""Vector similarity search over indexed code chunks."""

from __future__ import annotations

import uuid

from repopilot.db.repository import ChunkSearchMatch, ChunkStore
from repopilot.providers.base import EmbeddingProvider, TokenUsage


def search_by_vector(
    *,
    store: ChunkStore,
    embedder: EmbeddingProvider,
    indexed_commit_id: uuid.UUID,
    query_text: str,
    limit: int = 30,
) -> tuple[list[ChunkSearchMatch], TokenUsage]:
    """Embed `query_text` and return nearest chunks by cosine similarity."""
    if not query_text.strip() or limit <= 0:
        return [], TokenUsage()

    emb_result = embedder.embed_texts([query_text])
    if not emb_result.vectors:
        return [], emb_result.usage

    matches = store.vector_search(
        indexed_commit_id=indexed_commit_id,
        query_vector=emb_result.vectors[0],
        limit=limit,
    )
    return matches, emb_result.usage
