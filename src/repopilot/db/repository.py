"""Repository layer for storing and retrieving indexed code chunks."""

from __future__ import annotations

import math
import re
import uuid
from dataclasses import dataclass
from typing import Protocol

from sqlalchemy import Engine, delete, func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from repopilot.db.engine import check_compatible_embedding_dim
from repopilot.db.models import CodeChunk, IndexedCommit, Repository


@dataclass(frozen=True, slots=True)
class CodeChunkInput:
    """Chunk payload ready to persist into the store."""

    file_path: str
    symbol_name: str
    symbol_type: str
    start_line: int
    end_line: int
    content: str
    content_hash: str
    token_count: int
    embedding: list[float]


@dataclass(frozen=True, slots=True)
class StoredChunk:
    """Persisted code chunk returned by store queries."""

    id: uuid.UUID
    indexed_commit_id: uuid.UUID
    file_path: str
    symbol_name: str
    symbol_type: str
    start_line: int
    end_line: int
    content: str
    content_hash: str
    token_count: int
    embedding: list[float]


@dataclass(frozen=True, slots=True)
class ChunkSearchMatch:
    """Chunk matched by vector or keyword search along with its raw similarity/rank score."""

    chunk: StoredChunk
    score: float


_WORD_RE = re.compile(r"[A-Za-z0-9_]+")


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _row_to_stored_chunk(row: CodeChunk) -> StoredChunk:
    return StoredChunk(
        id=row.id,
        indexed_commit_id=row.indexed_commit_id,
        file_path=row.file_path,
        symbol_name=row.symbol_name,
        symbol_type=row.symbol_type,
        start_line=row.start_line,
        end_line=row.end_line,
        content=row.content,
        content_hash=row.content_hash,
        token_count=row.token_count,
        embedding=[float(v) for v in row.embedding],
    )


class ChunkStore(Protocol):
    """Storage protocol so ingestion and retrieval work against Postgres or in-memory fakes."""

    def get_or_create_repository(self, *, owner: str, name: str, url: str) -> uuid.UUID:
        """Return repository ID, creating the row if missing."""
        ...

    def is_commit_indexed(
        self,
        *,
        repo_id: uuid.UUID,
        commit_sha: str,
        embedding_model: str,
    ) -> bool:
        """Return True if this commit snapshot is already indexed and ready."""
        ...

    def begin_commit_index(
        self,
        *,
        repo_id: uuid.UUID,
        commit_sha: str,
        embedding_model: str,
        embedding_dim: int,
    ) -> uuid.UUID:
        """Create or reset a pending commit snapshot and return its ID."""
        ...

    def find_cached_embeddings(
        self,
        *,
        content_hashes: list[str],
        embedding_model: str,
        embedding_dim: int,
    ) -> dict[str, list[float]]:
        """Return previously computed embeddings keyed by `content_hash`."""
        ...

    def save_chunks(self, *, indexed_commit_id: uuid.UUID, chunks: list[CodeChunkInput]) -> int:
        """Persist chunks for an indexed commit and return the count saved."""
        ...

    def mark_commit_status(
        self,
        *,
        indexed_commit_id: uuid.UUID,
        status: str,
        chunk_count: int,
    ) -> None:
        """Update commit indexing status (`ready` or `failed`)."""
        ...

    def list_chunks(self, *, indexed_commit_id: uuid.UUID) -> list[StoredChunk]:
        """List all stored chunks for an indexed commit."""
        ...

    def get_indexed_commit_id(
        self,
        *,
        repo_id: uuid.UUID,
        commit_sha: str,
        embedding_model: str,
    ) -> uuid.UUID | None:
        """Return the ready `indexed_commit_id` for a commit/model pair, or None."""
        ...

    def get_latest_ready_commit(
        self,
        *,
        repo_id: uuid.UUID,
        embedding_model: str | None = None,
    ) -> tuple[uuid.UUID, str] | None:
        """Return `(indexed_commit_id, commit_sha)` for the latest ready commit of a repo."""
        ...

    def delete_repository(self, repo_id: uuid.UUID) -> bool:
        """Delete a repository and its indexed commits/chunks, returning True if existed."""
        ...

    def vector_search(
        self,
        *,
        indexed_commit_id: uuid.UUID,
        query_vector: list[float],
        limit: int = 30,
    ) -> list[ChunkSearchMatch]:
        """Return top chunks ordered by cosine similarity."""
        ...

    def keyword_search(
        self,
        *,
        indexed_commit_id: uuid.UUID,
        terms: list[str],
        limit: int = 30,
    ) -> list[ChunkSearchMatch]:
        """Return top chunks matching keyword terms."""
        ...


class PostgresChunkStore:
    """PostgreSQL + pgvector implementation of `ChunkStore`."""

    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def get_or_create_repository(self, *, owner: str, name: str, url: str) -> uuid.UUID:
        with Session(self._engine) as session:
            existing = session.scalar(
                select(Repository).where(Repository.owner == owner, Repository.name == name)
            )
            if existing is not None:
                return existing.id
            repo = Repository(owner=owner, name=name, url=url)
            session.add(repo)
            session.commit()
            return repo.id

    def is_commit_indexed(
        self,
        *,
        repo_id: uuid.UUID,
        commit_sha: str,
        embedding_model: str,
    ) -> bool:
        with Session(self._engine) as session:
            commit = session.scalar(
                select(IndexedCommit).where(
                    IndexedCommit.repo_id == repo_id,
                    IndexedCommit.commit_sha == commit_sha,
                    IndexedCommit.embedding_model == embedding_model,
                    IndexedCommit.status == "ready",
                )
            )
            return commit is not None

    def begin_commit_index(
        self,
        *,
        repo_id: uuid.UUID,
        commit_sha: str,
        embedding_model: str,
        embedding_dim: int,
    ) -> uuid.UUID:
        check_compatible_embedding_dim(self._engine, embedding_dim)
        with Session(self._engine) as session:
            existing = session.scalar(
                select(IndexedCommit).where(
                    IndexedCommit.repo_id == repo_id,
                    IndexedCommit.commit_sha == commit_sha,
                    IndexedCommit.embedding_model == embedding_model,
                )
            )
            if existing is not None:
                session.execute(delete(CodeChunk).where(CodeChunk.indexed_commit_id == existing.id))
                existing.embedding_dim = embedding_dim
                existing.status = "pending"
                existing.chunk_count = 0
                session.commit()
                return existing.id

            commit = IndexedCommit(
                repo_id=repo_id,
                commit_sha=commit_sha,
                embedding_model=embedding_model,
                embedding_dim=embedding_dim,
                status="pending",
                chunk_count=0,
            )
            session.add(commit)
            session.commit()
            return commit.id

    def find_cached_embeddings(
        self,
        *,
        content_hashes: list[str],
        embedding_model: str,
        embedding_dim: int,
    ) -> dict[str, list[float]]:
        if not content_hashes:
            return {}
        unique_hashes = list(set(content_hashes))
        cached: dict[str, list[float]] = {}
        with Session(self._engine) as session:
            for start in range(0, len(unique_hashes), 500):
                batch = unique_hashes[start : start + 500]
                stmt = (
                    select(CodeChunk.content_hash, CodeChunk.embedding)
                    .join(IndexedCommit, CodeChunk.indexed_commit_id == IndexedCommit.id)
                    .where(
                        CodeChunk.content_hash.in_(batch),
                        IndexedCommit.embedding_model == embedding_model,
                        IndexedCommit.embedding_dim == embedding_dim,
                        IndexedCommit.status == "ready",
                    )
                )
                if hasattr(stmt, "ext"):
                    from sqlalchemy.dialects.postgresql import distinct_on

                    stmt = stmt.ext(distinct_on(CodeChunk.content_hash))
                else:
                    stmt = stmt.distinct(CodeChunk.content_hash)
                rows = session.execute(stmt).all()
                for row in rows:
                    cached[row[0]] = [float(v) for v in row[1]]
        return cached

    def save_chunks(self, *, indexed_commit_id: uuid.UUID, chunks: list[CodeChunkInput]) -> int:
        if not chunks:
            return 0
        deduped: list[CodeChunkInput] = []
        seen_spans: set[tuple[str, str, int, int]] = set()
        for c in chunks:
            key = (c.file_path, c.symbol_name, c.start_line, c.end_line)
            if key in seen_spans:
                continue
            seen_spans.add(key)
            deduped.append(c)

        inserted = 0
        with Session(self._engine) as session:
            for start in range(0, len(deduped), 200):
                batch = deduped[start : start + 200]
                rows = [
                    {
                        "id": uuid.uuid4(),
                        "indexed_commit_id": indexed_commit_id,
                        "file_path": c.file_path,
                        "symbol_name": c.symbol_name,
                        "symbol_type": c.symbol_type,
                        "start_line": c.start_line,
                        "end_line": c.end_line,
                        "content": c.content,
                        "content_hash": c.content_hash,
                        "token_count": c.token_count,
                        "embedding": c.embedding,
                    }
                    for c in batch
                ]
                stmt = (
                    pg_insert(CodeChunk)
                    .values(rows)
                    .on_conflict_do_nothing(
                        index_elements=[
                            "indexed_commit_id",
                            "file_path",
                            "symbol_name",
                            "start_line",
                            "end_line",
                        ]
                    )
                    .returning(CodeChunk.id)
                )
                inserted += len(session.scalars(stmt).all())
            session.commit()
            return inserted

    def mark_commit_status(
        self,
        *,
        indexed_commit_id: uuid.UUID,
        status: str,
        chunk_count: int,
    ) -> None:
        with Session(self._engine) as session:
            commit = session.get(IndexedCommit, indexed_commit_id)
            if commit is not None:
                commit.status = status
                commit.chunk_count = chunk_count
                session.commit()

    def list_chunks(self, *, indexed_commit_id: uuid.UUID) -> list[StoredChunk]:
        with Session(self._engine) as session:
            rows = session.scalars(
                select(CodeChunk)
                .where(CodeChunk.indexed_commit_id == indexed_commit_id)
                .order_by(CodeChunk.file_path, CodeChunk.start_line)
            ).all()
            return [_row_to_stored_chunk(row) for row in rows]

    def get_indexed_commit_id(
        self,
        *,
        repo_id: uuid.UUID,
        commit_sha: str,
        embedding_model: str,
    ) -> uuid.UUID | None:
        with Session(self._engine) as session:
            commit = session.scalar(
                select(IndexedCommit).where(
                    IndexedCommit.repo_id == repo_id,
                    IndexedCommit.commit_sha == commit_sha,
                    IndexedCommit.embedding_model == embedding_model,
                    IndexedCommit.status == "ready",
                )
            )
            return commit.id if commit is not None else None

    def get_latest_ready_commit(
        self,
        *,
        repo_id: uuid.UUID,
        embedding_model: str | None = None,
    ) -> tuple[uuid.UUID, str] | None:
        with Session(self._engine) as session:
            stmt = select(IndexedCommit).where(
                IndexedCommit.repo_id == repo_id,
                IndexedCommit.status == "ready",
            )
            if embedding_model is not None:
                stmt = stmt.where(IndexedCommit.embedding_model == embedding_model)
            commit = session.scalar(stmt.order_by(IndexedCommit.indexed_at.desc()).limit(1))
            if commit is None:
                return None
            return commit.id, commit.commit_sha

    def delete_repository(self, repo_id: uuid.UUID) -> bool:
        with Session(self._engine) as session:
            repo = session.get(Repository, repo_id)
            if repo is None:
                return False
            session.delete(repo)
            session.commit()
            return True

    def vector_search(
        self,
        *,
        indexed_commit_id: uuid.UUID,
        query_vector: list[float],
        limit: int = 30,
    ) -> list[ChunkSearchMatch]:
        distance = CodeChunk.embedding.cosine_distance(query_vector)
        with Session(self._engine) as session:
            rows = session.execute(
                select(CodeChunk, (1.0 - distance).label("similarity"))
                .where(CodeChunk.indexed_commit_id == indexed_commit_id)
                .order_by(distance)
                .limit(limit)
            ).all()
            return [
                ChunkSearchMatch(chunk=_row_to_stored_chunk(row[0]), score=float(row[1]))
                for row in rows
            ]

    def keyword_search(
        self,
        *,
        indexed_commit_id: uuid.UUID,
        terms: list[str],
        limit: int = 30,
    ) -> list[ChunkSearchMatch]:
        safe_tokens = [
            match for term in terms for match in _WORD_RE.findall(term.lower()) if len(match) >= 2
        ]
        unique_tokens = list(dict.fromkeys(safe_tokens))[:25]
        if not unique_tokens:
            return []

        ts_query_expr = " | ".join(unique_tokens)
        ts_query = func.to_tsquery("english", ts_query_expr)
        rank_col = func.ts_rank_cd(CodeChunk.search_tsv, ts_query)
        with Session(self._engine) as session:
            rows = session.execute(
                select(CodeChunk, rank_col.label("rank"))
                .where(
                    CodeChunk.indexed_commit_id == indexed_commit_id,
                    CodeChunk.search_tsv.op("@@")(ts_query),
                )
                .order_by(rank_col.desc())
                .limit(limit)
            ).all()
            return [
                ChunkSearchMatch(chunk=_row_to_stored_chunk(row[0]), score=float(row[1]))
                for row in rows
            ]


class InMemoryChunkStore:
    """In-memory `ChunkStore` implementation for deterministic unit testing."""

    def __init__(self) -> None:
        self.repositories: dict[tuple[str, str], uuid.UUID] = {}
        self.commits: dict[uuid.UUID, dict[str, object]] = {}
        self.chunks: dict[uuid.UUID, list[StoredChunk]] = {}

    def get_or_create_repository(self, *, owner: str, name: str, url: str) -> uuid.UUID:
        del url
        key = (owner, name)
        if key not in self.repositories:
            self.repositories[key] = uuid.uuid4()
        return self.repositories[key]

    def is_commit_indexed(
        self,
        *,
        repo_id: uuid.UUID,
        commit_sha: str,
        embedding_model: str,
    ) -> bool:
        return any(
            c["repo_id"] == repo_id
            and c["commit_sha"] == commit_sha
            and c["embedding_model"] == embedding_model
            and c["status"] == "ready"
            for c in self.commits.values()
        )

    def begin_commit_index(
        self,
        *,
        repo_id: uuid.UUID,
        commit_sha: str,
        embedding_model: str,
        embedding_dim: int,
    ) -> uuid.UUID:
        for cid, meta in self.commits.items():
            if (
                meta["repo_id"] == repo_id
                and meta["commit_sha"] == commit_sha
                and meta["embedding_model"] == embedding_model
            ):
                meta["embedding_dim"] = embedding_dim
                meta["status"] = "pending"
                meta["chunk_count"] = 0
                self.chunks[cid] = []
                return cid

        cid = uuid.uuid4()
        self.commits[cid] = {
            "repo_id": repo_id,
            "commit_sha": commit_sha,
            "embedding_model": embedding_model,
            "embedding_dim": embedding_dim,
            "status": "pending",
            "chunk_count": 0,
        }
        self.chunks[cid] = []
        return cid

    def find_cached_embeddings(
        self,
        *,
        content_hashes: list[str],
        embedding_model: str,
        embedding_dim: int,
    ) -> dict[str, list[float]]:
        wanted = set(content_hashes)
        cached: dict[str, list[float]] = {}
        for cid, meta in self.commits.items():
            if (
                meta["status"] != "ready"
                or meta["embedding_model"] != embedding_model
                or meta["embedding_dim"] != embedding_dim
            ):
                continue
            for chunk in self.chunks.get(cid, []):
                if chunk.content_hash in wanted:
                    cached[chunk.content_hash] = list(chunk.embedding)
        return cached

    def save_chunks(self, *, indexed_commit_id: uuid.UUID, chunks: list[CodeChunkInput]) -> int:
        bucket = self.chunks.setdefault(indexed_commit_id, [])
        existing_spans = {(c.file_path, c.symbol_name, c.start_line, c.end_line) for c in bucket}
        added = 0
        for c in chunks:
            key = (c.file_path, c.symbol_name, c.start_line, c.end_line)
            if key in existing_spans:
                continue
            existing_spans.add(key)
            bucket.append(
                StoredChunk(
                    id=uuid.uuid4(),
                    indexed_commit_id=indexed_commit_id,
                    file_path=c.file_path,
                    symbol_name=c.symbol_name,
                    symbol_type=c.symbol_type,
                    start_line=c.start_line,
                    end_line=c.end_line,
                    content=c.content,
                    content_hash=c.content_hash,
                    token_count=c.token_count,
                    embedding=list(c.embedding),
                )
            )
            added += 1
        return added

    def mark_commit_status(
        self,
        *,
        indexed_commit_id: uuid.UUID,
        status: str,
        chunk_count: int,
    ) -> None:
        if indexed_commit_id in self.commits:
            self.commits[indexed_commit_id]["status"] = status
            self.commits[indexed_commit_id]["chunk_count"] = chunk_count

    def list_chunks(self, *, indexed_commit_id: uuid.UUID) -> list[StoredChunk]:
        return list(self.chunks.get(indexed_commit_id, []))

    def get_indexed_commit_id(
        self,
        *,
        repo_id: uuid.UUID,
        commit_sha: str,
        embedding_model: str,
    ) -> uuid.UUID | None:
        for cid, meta in self.commits.items():
            if (
                meta["repo_id"] == repo_id
                and meta["commit_sha"] == commit_sha
                and meta["embedding_model"] == embedding_model
                and meta["status"] == "ready"
            ):
                return cid
        return None

    def get_latest_ready_commit(
        self,
        *,
        repo_id: uuid.UUID,
        embedding_model: str | None = None,
    ) -> tuple[uuid.UUID, str] | None:
        matches = [
            (cid, str(meta["commit_sha"]))
            for cid, meta in self.commits.items()
            if meta["repo_id"] == repo_id
            and meta["status"] == "ready"
            and (embedding_model is None or meta["embedding_model"] == embedding_model)
        ]
        return matches[-1] if matches else None

    def delete_repository(self, repo_id: uuid.UUID) -> bool:
        removed_keys = [k for k, uid in self.repositories.items() if uid == repo_id]
        for k in removed_keys:
            del self.repositories[k]
        commit_ids = [cid for cid, meta in self.commits.items() if meta["repo_id"] == repo_id]
        for cid in commit_ids:
            self.commits.pop(cid, None)
            self.chunks.pop(cid, None)
        return bool(removed_keys or commit_ids)

    def vector_search(
        self,
        *,
        indexed_commit_id: uuid.UUID,
        query_vector: list[float],
        limit: int = 30,
    ) -> list[ChunkSearchMatch]:
        matches = [
            ChunkSearchMatch(
                chunk=chunk,
                score=_cosine_similarity(query_vector, chunk.embedding),
            )
            for chunk in self.chunks.get(indexed_commit_id, [])
        ]
        matches.sort(key=lambda m: m.score, reverse=True)
        return matches[:limit]

    def keyword_search(
        self,
        *,
        indexed_commit_id: uuid.UUID,
        terms: list[str],
        limit: int = 30,
    ) -> list[ChunkSearchMatch]:
        unique_terms = list(
            dict.fromkeys(
                match
                for term in terms
                for match in _WORD_RE.findall(term.lower())
                if len(match) >= 2
            )
        )
        if not unique_terms:
            return []

        matches: list[ChunkSearchMatch] = []
        for chunk in self.chunks.get(indexed_commit_id, []):
            path_tokens = set(_WORD_RE.findall(chunk.file_path.lower()))
            symbol_tokens = set(_WORD_RE.findall(chunk.symbol_name.lower()))
            body_tokens = _WORD_RE.findall(chunk.content.lower())
            body_set = set(body_tokens)

            score = 0.0
            for term in unique_terms:
                if term in symbol_tokens:
                    score += 3.0
                if term in path_tokens:
                    score += 2.0
                if term in body_set:
                    tf = body_tokens.count(term)
                    score += 1.0 + math.log1p(tf)

            if score > 0.0:
                matches.append(ChunkSearchMatch(chunk=chunk, score=score))

        matches.sort(key=lambda m: m.score, reverse=True)
        return matches[:limit]
