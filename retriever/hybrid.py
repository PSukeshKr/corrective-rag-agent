"""Hybrid retriever combining Dense + BM25 via Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

from typing import Sequence

from models.schemas import DocumentChunk
from retriever.bm25 import BM25Retriever
from retriever.dense import DenseRetriever


class HybridRetriever:
    """Combines dense semantic search and BM25 lexical search using RRF."""

    def __init__(
        self,
        k: int = 60,
        dense_model_name: str = "all-MiniLM-L6-v2",
        dense_retriever: DenseRetriever | None = None,
        bm25_retriever: BM25Retriever | None = None,
    ) -> None:
        if k < 1:
            raise ValueError("RRF constant k must be >= 1")
        self.k = k
        self.dense_ret = dense_retriever or DenseRetriever(model_name=dense_model_name)
        self.bm25_ret = bm25_retriever or BM25Retriever()
        self.documents: list[str] = []

    def build_index(self, documents: Sequence[str]) -> None:
        """Build both dense and sparse indices over the same document corpus."""
        self.documents = [doc for doc in documents if doc and doc.strip()]
        self.dense_ret.build_index(self.documents)
        self.bm25_ret.build_index(self.documents)

    def retrieve(self, query: str, top_k: int = 3) -> list[DocumentChunk]:
        """Fuse dense and BM25 rankings via RRF: score = sum(1 / (k + rank))."""
        if not self.documents or top_k <= 0 or not query.strip():
            return []

        pool_size = len(self.documents)
        dense_res = self.dense_ret.retrieve(query, top_k=pool_size)
        bm25_res = [r for r in self.bm25_ret.retrieve(query, top_k=pool_size) if r.score > 0.0]

        rrf_scores: dict[str, float] = {}
        doc_lookup: dict[str, DocumentChunk] = {}

        for rank, chunk in enumerate(dense_res, start=1):
            rrf_scores[chunk.text] = rrf_scores.get(chunk.text, 0.0) + 1.0 / (self.k + rank)
            doc_lookup.setdefault(chunk.text, chunk)

        for rank, chunk in enumerate(bm25_res, start=1):
            rrf_scores[chunk.text] = rrf_scores.get(chunk.text, 0.0) + 1.0 / (self.k + rank)
            doc_lookup.setdefault(chunk.text, chunk)

        sorted_items = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)
        return [
            DocumentChunk(
                id=doc_lookup[text].id,
                text=text,
                score=round(score, 6),
                source="hybrid",
                metadata=doc_lookup[text].metadata,
            )
            for text, score in sorted_items[:top_k]
        ]
