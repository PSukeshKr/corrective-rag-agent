"""Unit tests for DenseRetriever with real FAISS IndexFlatIP."""

from typing import Sequence

import numpy as np

from retriever.dense import DenseRetriever


class FakeEncoder:
    """Deterministic keyword-based encoder for fast offline FAISS tests."""

    VOCAB = ("paris", "python", "curie", "einstein", "zero")

    def encode(
        self,
        sentences: Sequence[str],
        show_progress_bar: bool = False,
        batch_size: int = 64,
    ) -> np.ndarray:
        rows = []
        for s in sentences:
            low = s.lower()
            if "zero" in low:
                rows.append([0.0] * len(self.VOCAB))
            else:
                rows.append([1.0 if word in low else 0.01 for word in self.VOCAB])
        return np.asarray(rows, dtype=np.float32)


def test_dense_retriever_cosine_similarity_ranking() -> None:
    docs = [
        "The Eiffel Tower is in Paris.",
        "Python is a programming language.",
        "Albert Einstein developed relativity.",
    ]
    retriever = DenseRetriever(encoder=FakeEncoder())
    retriever.build_index(docs)

    results = retriever.retrieve("Where is Paris?", top_k=2)
    assert len(results) == 2
    assert results[0].text == docs[0]
    assert results[0].source == "dense"
    assert results[0].score > results[1].score


def test_dense_retriever_zero_vector_and_empty_corpus() -> None:
    retriever = DenseRetriever(encoder=FakeEncoder())
    retriever.build_index([])
    assert retriever.retrieve("paris") == []

    retriever.build_index(["zero vector test", "paris city"])
    results = retriever.retrieve("paris", top_k=2)
    assert len(results) == 2
    assert not np.isnan(results[0].score)
