"""LangChain vector store backed by VectorLake.

Install with ``pip install "vector_lake[langchain]"``.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterable
from typing import Any, Callable

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore
from langchain_core.vectorstores.utils import maximal_marginal_relevance

from vector_lake import VectorLake

logger = logging.getLogger(__name__)
DEFAULT_K = 4


def _default_embedding() -> Embeddings:
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError as exc:  # pragma: no cover - depends on optional extras
        raise ImportError(
            "No embedding given. Pass embedding=..., or install "
            "langchain-huggingface and sentence-transformers to use the default "
            "all-MiniLM-L6-v2 model."
        ) from exc
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


class VectorLakeStore(VectorStore):
    """LangChain ``VectorStore`` interface over a :class:`VectorLake`."""

    def __init__(
        self,
        location: str = ".vector_lake",
        dimension: int | None = None,
        embedding: Embeddings | None = None,
        **opts: Any,
    ) -> None:
        self._embedding_function = embedding or _default_embedding()
        if dimension is None:
            dimension = len(self._embedding_function.embed_query("dimension probe"))
        opts = {"approx_shards": 16, **opts}
        self._client = VectorLake(location=location, dimension=dimension, **opts)

    @property
    def embeddings(self) -> Embeddings:
        return self._embedding_function

    @property
    def client(self) -> VectorLake:
        return self._client

    def add_texts(
        self,
        texts: Iterable[str],
        metadatas: list[dict] | None = None,
        *,
        ids: list[str] | None = None,
        **kwargs: Any,
    ) -> list[str]:
        """Embed ``texts``, add them and persist. Returns the row ids."""
        texts = list(texts)
        if not texts:
            return []
        embeddings = self._embedding_function.embed_documents(texts)
        out = []
        for idx, (text, embedding) in enumerate(zip(texts, embeddings)):
            metadata = metadatas[idx] if metadatas else {}
            uid = ids[idx] if ids and ids[idx] else None
            out.append(self._client.add(embedding, metadata, text, id=uid))
        self._client.persist()
        return out

    async def aadd_texts(
        self,
        texts: Iterable[str],
        metadatas: list[dict] | None = None,
        **kwargs: Any,
    ) -> list[str]:
        return await asyncio.to_thread(self.add_texts, texts, metadatas, **kwargs)

    @staticmethod
    def _to_document(row: dict) -> Document:
        return Document(
            page_content=row["document"], metadata=row["metadata"], id=row["id"]
        )

    def similarity_search_by_vector(
        self, embedding: list[float], k: int = DEFAULT_K, **kwargs: Any
    ) -> list[Document]:
        return [
            self._to_document(r) for r in self._client.query(embedding, n_results=k)
        ]

    def similarity_search(
        self, query: str, k: int = DEFAULT_K, **kwargs: Any
    ) -> list[Document]:
        embedding = self._embedding_function.embed_query(query)
        return self.similarity_search_by_vector(embedding, k=k, **kwargs)

    def similarity_search_with_score(
        self, query: str, k: int = DEFAULT_K, **kwargs: Any
    ) -> list[tuple[Document, float]]:
        """Return ``(document, cosine_distance)`` pairs; lower is more similar."""
        embedding = self._embedding_function.embed_query(query)
        return [
            (self._to_document(row), distance)
            for row, distance in self._client.query_with_scores(embedding, n_results=k)
        ]

    def _select_relevance_score_fn(self) -> Callable[[float], float]:
        return self._cosine_relevance_score_fn

    def max_marginal_relevance_search_by_vector(
        self,
        embedding: list[float],
        k: int = DEFAULT_K,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        **kwargs: Any,
    ) -> list[Document]:
        rows = self._client.query(embedding, n_results=fetch_k)
        if not rows:
            return []
        selected = maximal_marginal_relevance(
            np.asarray(embedding),
            [np.asarray(r["vector"]) for r in rows],
            k=k,
            lambda_mult=lambda_mult,
        )
        return [self._to_document(rows[i]) for i in selected]

    def max_marginal_relevance_search(
        self,
        query: str,
        k: int = DEFAULT_K,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        **kwargs: Any,
    ) -> list[Document]:
        embedding = self._embedding_function.embed_query(query)
        return self.max_marginal_relevance_search_by_vector(
            embedding, k=k, fetch_k=fetch_k, lambda_mult=lambda_mult, **kwargs
        )

    @classmethod
    def from_texts(
        cls,
        texts: list[str],
        embedding: Embeddings,
        metadatas: list[dict] | None = None,
        *,
        ids: list[str] | None = None,
        **kwargs: Any,
    ) -> VectorLakeStore:
        instance = cls(embedding=embedding, **kwargs)
        instance.add_texts(texts, metadatas=metadatas, ids=ids)
        return instance

    @classmethod
    async def afrom_texts(
        cls: type[VectorLakeStore],
        texts: list[str],
        embedding: Embeddings,
        metadatas: list[dict] | None = None,
        **kwargs: Any,
    ) -> VectorLakeStore:
        return await asyncio.to_thread(
            cls.from_texts, texts, embedding, metadatas, **kwargs
        )
