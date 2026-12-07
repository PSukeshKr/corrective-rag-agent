"""BM25 lexical retriever using rank_bm25."""

from __future__ import annotations

import re
from typing import Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from models.schemas import DocumentChunk


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenization that strips attached punctuation."""
    return re.findall(r"\w+", text.lower())


class BM25Retriever:
    """Sparse keyword retriever backed by BM25Okapi."""

    def __init__(self) -> None:
        self.bm25: BM25Okapi | None = None
        self.documents: list[str] = []

    def build_index(self, documents: Sequence[str]) -> None:
        """Tokenize documents and construct the BM25 index."""
        self.documents = [doc for doc in documents if doc and doc.strip()]
        if not self.documents:
            self.bm25 = None
            return
        tokenized = [_tokenize(doc) for doc in self.documents]
        self.bm25 = BM25Okapi(tokenized)

    def retrieve(self, query: str, top_k: int = 3) -> list[DocumentChunk]:
        """Return the top-k documents ranked by BM25 score."""
        if not self.documents or self.bm25 is None or top_k <= 0:
            return []

        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)
        k = min(top_k, len(self.documents))
        top_indices = np.argsort(scores)[-k:][::-1]

        return [
            DocumentChunk(
                id=f"doc-{int(idx)}",
                text=self.documents[int(idx)],
                score=float(scores[int(idx)]),
                source="bm25",
                metadata={"doc_index": int(idx)},
            )
            for idx in top_indices
        ]
