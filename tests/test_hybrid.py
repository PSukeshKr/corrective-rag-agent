"""Unit tests for HybridRetriever Reciprocal Rank Fusion (RRF)."""

import pytest

from models.schemas import DocumentChunk
from retriever.hybrid import HybridRetriever


class StubDense:
    def __init__(self, ranking: list[DocumentChunk]) -> None:
        self._ranking = ranking
        self.documents: list[str] = []

    def build_index(self, documents: list[str]) -> None:
        self.documents = list(documents)

    def retrieve(self, query: str, top_k: int = 3) -> list[DocumentChunk]:
        return self._ranking[:top_k]


class StubBM25:
    def __init__(self, ranking: list[DocumentChunk]) -> None:
        self._ranking = ranking
        self.documents: list[str] = []

    def build_index(self, documents: list[str]) -> None:
        self.documents = list(documents)

    def retrieve(self, query: str, top_k: int = 3) -> list[DocumentChunk]:
        return self._ranking[:top_k]


def test_hybrid_rrf_boosts_consensus_and_filters_zero_bm25() -> None:
    doc_a = "Doc A: semantic only"
    doc_b = "Doc B: consensus in both"
    doc_c = "Doc C: zero bm25 score"

    dense = StubDense(
        [
            DocumentChunk(id="0", text=doc_a, score=0.9, source="dense"),
            DocumentChunk(id="1", text=doc_b, score=0.8, source="dense"),
            DocumentChunk(id="2", text=doc_c, score=0.1, source="dense"),
        ]
    )
    bm25 = StubBM25(
        [
            DocumentChunk(id="1", text=doc_b, score=5.0, source="bm25"),
            DocumentChunk(id="2", text=doc_c, score=0.0, source="bm25"),
        ]
    )

    hybrid = HybridRetriever(k=60, dense_retriever=dense, bm25_retriever=bm25)  # type: ignore[arg-type]
    hybrid.build_index([doc_a, doc_b, doc_c])

    results = hybrid.retrieve("test query", top_k=3)
    assert results[0].text == doc_b
    assert results[0].source == "hybrid"
    # Doc C had rank 3 in dense and 0.0 in BM25 (filtered), so its score is 1/(60+3)
    assert results[-1].score == pytest.approx(1.0 / 63.0, abs=1e-6)


def test_hybrid_invalid_k_raises() -> None:
    with pytest.raises(ValueError):
        HybridRetriever(k=0)
