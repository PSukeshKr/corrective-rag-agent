"""Dense semantic retriever using SentenceTransformer embeddings and FAISS."""

from __future__ import annotations

from typing import Any, Protocol, Sequence

import numpy as np

from models.schemas import DocumentChunk


class EmbeddingEncoder(Protocol):
    """Minimal encoder interface satisfied by SentenceTransformer or test doubles."""

    def encode(
        self,
        sentences: Sequence[str],
        show_progress_bar: bool = False,
        batch_size: int = 64,
    ) -> np.ndarray: ...


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Normalize rows to unit L2 norm while guarding against zero vectors."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return arr / norms


class _NumpyFlatIPIndex:
    """Pure-NumPy inner-product index fallback when FAISS is unavailable or blocked."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self._vectors: np.ndarray | None = None

    @property
    def ntotal(self) -> int:
        return 0 if self._vectors is None else int(self._vectors.shape[0])

    def add(self, vectors: np.ndarray) -> None:
        arr = np.asarray(vectors, dtype=np.float32)
        if self._vectors is None:
            self._vectors = arr
        else:
            self._vectors = np.vstack([self._vectors, arr])

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        if self._vectors is None or self.ntotal == 0:
            empty_scores = np.zeros((queries.shape[0], 0), dtype=np.float32)
            empty_idx = np.zeros((queries.shape[0], 0), dtype=np.int64)
            return empty_scores, empty_idx

        sims = queries @ self._vectors.T
        top_k = min(k, self.ntotal)
        indices = np.argsort(-sims, axis=1)[:, :top_k]
        scores = np.take_along_axis(sims, indices, axis=1)
        return scores.astype(np.float32), indices.astype(np.int64)


class DenseRetriever:
    """Dense vector retriever using L2-normalized embeddings and FAISS IndexFlatIP."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        encoder: EmbeddingEncoder | None = None,
    ) -> None:
        self.model_name = model_name
        self._encoder: EmbeddingEncoder | None = encoder
        self.index: Any = None
        self.documents: list[str] = []

    @property
    def model(self) -> EmbeddingEncoder:
        """Lazy-load SentenceTransformer on first use unless injected."""
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer

            self._encoder = SentenceTransformer(self.model_name)
        return self._encoder

    def build_index(self, documents: Sequence[str]) -> None:
        """Encode documents and populate a cosine-similarity FAISS (or NumPy) index."""
        self.documents = [doc for doc in documents if doc and doc.strip()]
        if not self.documents:
            self.index = None
            return

        raw_embeddings = self.model.encode(
            self.documents,
            show_progress_bar=False,
            batch_size=64,
        )
        embeddings = _l2_normalize(raw_embeddings)
        dim = embeddings.shape[1]
        try:
            import faiss

            self.index = faiss.IndexFlatIP(dim)
        except (ImportError, OSError):
            self.index = _NumpyFlatIPIndex(dim)
        self.index.add(embeddings)

    def retrieve(self, query: str, top_k: int = 3) -> list[DocumentChunk]:
        """Return top-k documents by cosine similarity."""
        if not self.documents or self.index is None or top_k <= 0 or not query.strip():
            return []

        qv = _l2_normalize(self.model.encode([query], show_progress_bar=False))
        k = min(top_k, len(self.documents))
        scores, indices = self.index.search(qv, k)

        results: list[DocumentChunk] = []
        for score, idx in zip(scores[0], indices[0]):
            if int(idx) < 0:
                continue
            doc_idx = int(idx)
            results.append(
                DocumentChunk(
                    id=f"doc-{doc_idx}",
                    text=self.documents[doc_idx],
                    score=float(score),
                    source="dense",
                    metadata={"doc_index": doc_idx},
                )
            )
        return results
