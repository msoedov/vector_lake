"""Agno vector database backed by VectorLake.

Install with ``pip install "vector_lake[agno]"``.

Example::

    from agno.agent import Agent
    from agno.knowledge.knowledge import Knowledge
    from vector_lake.agno import VectorLakeDb

    knowledge = Knowledge(vector_db=VectorLakeDb(location="s3://bucket/kb"))
    knowledge.insert(url="https://docs.agno.com/introduction.md")
    agent = Agent(knowledge=knowledge, search_knowledge=True)
"""

from __future__ import annotations

import asyncio
import threading
from hashlib import md5
from typing import Any, Callable

from agno.filters import (
    AND,
    CONTAINS,
    EQ,
    GT,
    GTE,
    IN,
    LT,
    LTE,
    NEQ,
    NOT,
    OR,
    STARTSWITH,
    FilterExpr,
)
from agno.knowledge.document import Document
from agno.knowledge.embedder import Embedder
from agno.utils.log import log_debug, log_warning
from agno.vectordb.base import VectorDb, retrievable_documents
from agno.vectordb.search import SearchType

from vector_lake import VectorLake

# Keys this adapter keeps in each row's metadata next to the user's own.
NAME = "name"
CONTENT_ID = "content_id"
CONTENT_HASH = "content_hash"
USER_ID = "_user_id"
RESERVED = (NAME, CONTENT_ID, CONTENT_HASH, USER_ID)

Predicate = Callable[[dict], bool]


def _default_embedder() -> Embedder:
    from agno.knowledge.embedder.openai import OpenAIEmbedder

    return OpenAIEmbedder()


def _compare(op, value) -> bool:
    try:
        return bool(op(value))
    except TypeError:  # e.g. comparing str with int
        return False


def _filter_expr_predicate(expr: FilterExpr) -> Callable[[dict], bool]:
    """Compile an agno filter expression to ``predicate(metadata) -> bool``."""
    missing = object()
    if isinstance(expr, AND):
        parts = [_filter_expr_predicate(e) for e in expr.expressions]
        return lambda m: all(p(m) for p in parts)
    if isinstance(expr, OR):
        parts = [_filter_expr_predicate(e) for e in expr.expressions]
        return lambda m: any(p(m) for p in parts)
    if isinstance(expr, NOT):
        inner = _filter_expr_predicate(expr.expression)
        return lambda m: not inner(m)
    key = getattr(expr, "key")
    if isinstance(expr, EQ):
        return lambda m: m.get(key, missing) == expr.value
    if isinstance(expr, NEQ):
        return lambda m: m.get(key, missing) != expr.value
    if isinstance(expr, IN):
        values = list(expr.values)
        return lambda m: key in m and m[key] in values
    if isinstance(expr, GT):
        return lambda m: key in m and _compare(lambda v: v > expr.value, m[key])
    if isinstance(expr, GTE):
        return lambda m: key in m and _compare(lambda v: v >= expr.value, m[key])
    if isinstance(expr, LT):
        return lambda m: key in m and _compare(lambda v: v < expr.value, m[key])
    if isinstance(expr, LTE):
        return lambda m: key in m and _compare(lambda v: v <= expr.value, m[key])
    if isinstance(expr, CONTAINS):
        return lambda m: isinstance(m.get(key), str) and expr.value in m[key]
    if isinstance(expr, STARTSWITH):
        return lambda m: isinstance(m.get(key), str) and m[key].startswith(expr.value)
    raise ValueError(f"Unsupported filter expression: {expr!r}")


def _metadata_predicate(filters: Any) -> Callable[[dict], bool] | None:
    """Turn agno search filters (dict or list of FilterExpr) into a predicate."""
    if not filters:
        return None
    if isinstance(filters, dict):
        expected = dict(filters)
        return lambda m: all(k in m and m[k] == v for k, v in expected.items())
    if isinstance(filters, FilterExpr):
        filters = [filters]
    if isinstance(filters, list):
        parts = [_filter_expr_predicate(f) for f in filters]
        return lambda m: all(p(m) for p in parts)
    raise TypeError(f"Unsupported filters type: {type(filters).__name__}")


def _meta(row: dict) -> dict:
    metadata = row.get("metadata")
    return metadata if isinstance(metadata, dict) else {}


class VectorLakeDb(VectorDb):
    """Agno ``VectorDb`` over a :class:`~vector_lake.VectorLake`.

    Args:
        location: Local directory or ``s3://bucket/prefix``.
        embedder: Agno embedder; defaults to ``OpenAIEmbedder``.
        dimension: Vector size; defaults to ``embedder.dimensions``.
        approx_shards: Number of shards (rounded to a power of two).
        **lake_options: Passed to :class:`VectorLake` (``use_hnsw``...). Search is
            exact over all shards unless ``n_probes`` is given.

    Rows written with a ``user_id`` belong to that user: searches with that
    ``user_id`` see them plus the shared rows (written with ``user_id=None``),
    and searches without a ``user_id`` see everything.
    """

    def __init__(
        self,
        location: str = ".vector_lake",
        embedder: Embedder | None = None,
        dimension: int | None = None,
        approx_shards: int = 16,
        *,
        id: str | None = None,
        name: str | None = None,
        description: str | None = None,
        similarity_threshold: float | None = None,
        **lake_options: Any,
    ) -> None:
        super().__init__(
            id=id,
            name=name,
            description=description,
            similarity_threshold=similarity_threshold,
        )
        self.location = location
        self.embedder: Embedder = embedder or _default_embedder()
        resolved = dimension or self.embedder.dimensions
        if not resolved:
            raise ValueError("dimension is unknown: pass dimension=...")
        self.dimension: int = resolved
        self.approx_shards = approx_shards
        self.lake_options = lake_options
        self.search_type = SearchType.vector
        self._lock = threading.RLock()
        self._client: VectorLake | None = None

    # ------------------------------------------------------------------ setup
    @property
    def client(self) -> VectorLake:
        with self._lock:
            if self._client is None:
                self._client = VectorLake(
                    location=self.location,
                    dimension=self.dimension,
                    approx_shards=self.approx_shards,
                    **self.lake_options,
                )
                if self.lake_options.get("n_probes") is None:
                    # Exact search by default: question-to-passage similarities
                    # are low (cosine ~0.3-0.6), where LSH routing misses ~20%
                    # of matches. Pass n_probes=... for approximate search.
                    self._client.n_probes = self._client.num_shards
            return self._client

    def create(self) -> None:
        self.client  # shards are created lazily on first write

    async def async_create(self) -> None:
        await asyncio.to_thread(self.create)

    def exists(self) -> bool:
        with self._lock:
            return next(self.client.rows(), None) is not None

    async def async_exists(self) -> bool:
        return await asyncio.to_thread(self.exists)

    def get_supported_search_types(self) -> list[str]:
        return [SearchType.vector.value]

    # ---------------------------------------------------------------- lookups
    def _any(self, predicate: Predicate) -> bool:
        with self._lock:
            return next(self.client.rows(where=predicate), None) is not None

    def name_exists(self, name: str) -> bool:
        return self._any(lambda r: _meta(r).get(NAME) == name)

    async def async_name_exists(self, name: str) -> bool:  # type: ignore[override]
        return await asyncio.to_thread(self.name_exists, name)

    def id_exists(self, id: str) -> bool:
        return self._any(lambda r: r.get("id") == id)

    def content_hash_exists(
        self, content_hash: str, user_id: str | None = None
    ) -> bool:
        return self._any(
            lambda r: _meta(r).get(CONTENT_HASH) == content_hash
            and _meta(r).get(USER_ID) == user_id
        )

    # ----------------------------------------------------------------- writes
    def _embed(self, documents: list[Document]) -> list[Document]:
        for document in documents:
            if document.embedding is None:
                document.embed(embedder=self.embedder)
        return retrievable_documents(documents)

    @staticmethod
    def _row_id(document: Document, content_hash: str, user_id: str | None) -> str:
        base = document.id or md5(document.content.encode()).hexdigest()
        return md5(f"{base}_{content_hash}_{user_id}".encode()).hexdigest()

    def _write(
        self,
        content_hash: str,
        documents: list[Document],
        filters: dict[str, Any] | None,
        user_id: str | None,
    ) -> None:
        for document in documents:
            metadata = {**(document.meta_data or {}), **(filters or {})}
            metadata[NAME] = document.name
            metadata[CONTENT_ID] = document.content_id
            metadata[CONTENT_HASH] = content_hash
            metadata[USER_ID] = user_id
            self.client.add(
                document.embedding or [],
                metadata=metadata,
                document=document.content,
                id=self._row_id(document, content_hash, user_id),
            )
        self.client.persist()
        log_debug(f"VectorLakeDb: wrote {len(documents)} documents")

    def insert(
        self,
        content_hash: str,
        documents: list[Document],
        filters: dict[str, Any] | None = None,
        user_id: str | None = None,
    ) -> None:
        documents = self._embed(documents)
        with self._lock:
            self._write(content_hash, documents, filters, user_id)

    async def async_insert(
        self,
        content_hash: str,
        documents: list[Document],
        filters: dict[str, Any] | None = None,
        user_id: str | None = None,
    ) -> None:
        await asyncio.to_thread(self.insert, content_hash, documents, filters, user_id)

    def upsert_available(self) -> bool:
        return True

    def upsert(
        self,
        content_hash: str,
        documents: list[Document],
        filters: dict[str, Any] | None = None,
        user_id: str | None = None,
    ) -> None:
        # Embed first, so a failed embedding never deletes the old chunks.
        documents = self._embed(documents)
        with self._lock:
            self.client.delete_where(
                lambda r: _meta(r).get(CONTENT_HASH) == content_hash
                and _meta(r).get(USER_ID) == user_id
            )
            self._write(content_hash, documents, filters, user_id)

    async def async_upsert(
        self,
        content_hash: str,
        documents: list[Document],
        filters: dict[str, Any] | None = None,
        user_id: str | None = None,
    ) -> None:
        await asyncio.to_thread(self.upsert, content_hash, documents, filters, user_id)

    def update_metadata(self, content_id: str, metadata: dict[str, Any]) -> None:
        def merge(row: dict) -> None:
            row["metadata"] = {**_meta(row), **metadata}

        with self._lock:
            n = self.client.update_where(
                lambda r: _meta(r).get(CONTENT_ID) == content_id, merge
            )
            if n:
                self.client.persist()
            else:
                log_warning(f"VectorLakeDb: no documents with content_id {content_id}")

    # ----------------------------------------------------------------- search
    def _to_document(self, row: dict) -> Document:
        metadata = {k: v for k, v in _meta(row).items() if k not in RESERVED}
        return Document(
            id=row["id"],
            name=_meta(row).get(NAME),
            content=row.get("document") or "",
            meta_data=metadata,
            embedding=list(map(float, row["vector"])),
            embedder=self.embedder,
            content_id=_meta(row).get(CONTENT_ID),
        )

    def search(
        self,
        query: str,
        limit: int = 5,
        filters: Any = None,
        user_id: str | None = None,
    ) -> list[Document]:
        embedding = self.embedder.get_embedding(query)
        if not embedding:
            log_warning(f"VectorLakeDb: could not embed query {query!r}")
            return []

        metadata_matches = _metadata_predicate(filters)

        def where(row: dict) -> bool:
            meta = _meta(row)
            if user_id is not None and meta.get(USER_ID) not in (None, user_id):
                return False
            return metadata_matches is None or metadata_matches(meta)

        needs_filter = user_id is not None or metadata_matches is not None
        with self._lock:
            pairs = self.client.query_with_scores(
                embedding, n_results=limit, where=where if needs_filter else None
            )
        documents = []
        for row, distance in pairs:
            if self.similarity_threshold is not None:
                if 1.0 - distance < self.similarity_threshold:
                    continue
            documents.append(self._to_document(row))
        if self.reranker:
            documents = self.reranker.rerank(query=query, documents=documents)
        return documents

    async def async_search(
        self,
        query: str,
        limit: int = 5,
        filters: Any = None,
        user_id: str | None = None,
    ) -> list[Document]:
        return await asyncio.to_thread(self.search, query, limit, filters, user_id)

    # ---------------------------------------------------------------- deletes
    def _delete(self, predicate: Predicate) -> bool:
        with self._lock:
            n = self.client.delete_where(predicate)
            if n:
                self.client.persist()
            return n > 0

    def drop(self) -> None:
        with self._lock:
            self.client.delete()
            self._client = None

    async def async_drop(self) -> None:
        await asyncio.to_thread(self.drop)

    def delete(self) -> bool:
        self.drop()
        return True

    def delete_by_id(self, id: str) -> bool:
        return self._delete(lambda r: r.get("id") == id)

    def delete_by_name(self, name: str) -> bool:
        return self._delete(lambda r: _meta(r).get(NAME) == name)

    def delete_by_metadata(self, metadata: dict[str, Any]) -> bool:
        if not metadata:
            return False
        return self._delete(
            lambda r: all(
                k in _meta(r) and _meta(r)[k] == v for k, v in metadata.items()
            )
        )

    def delete_by_content_id(self, content_id: str, user_id: str | None = None) -> bool:
        return self._delete(
            lambda r: _meta(r).get(CONTENT_ID) == content_id
            and (user_id is None or _meta(r).get(USER_ID) == user_id)
        )


__all__ = ["VectorLakeDb"]
