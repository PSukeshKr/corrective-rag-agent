"""Cross-encoder retrieval evaluator for Corrective RAG."""

from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np

from models.schemas import (
    DocumentChunk,
    EvaluationVerdict,
    RetrievalGrade,
    ScoredDocument,
)


class CrossEncoderModel(Protocol):
    """Minimal CrossEncoder interface for production and unit-test doubles."""

    def predict(self, sentences: Sequence[Sequence[str]]) -> Sequence[float] | np.ndarray: ...


class RetrievalEvaluator:
    """Grades retrieved documents as CORRECT, AMBIGUOUS, or INCORRECT."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        correct_threshold: float = 2.0,
        incorrect_threshold: float = -2.0,
        model: CrossEncoderModel | None = None,
    ) -> None:
        if incorrect_threshold >= correct_threshold:
            raise ValueError("incorrect_threshold must be less than correct_threshold")
        self.model_name = model_name
        self.correct_threshold = correct_threshold
        self.incorrect_threshold = incorrect_threshold
        self._model: CrossEncoderModel | None = model

    @property
    def model(self) -> CrossEncoderModel:
        """Lazy-load CrossEncoder on first use unless injected."""
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return self._model

    def label(self, score: float) -> RetrievalGrade:
        """Map a raw cross-encoder logit score to a RetrievalGrade."""
        if score > self.correct_threshold:
            return RetrievalGrade.CORRECT
        if score > self.incorrect_threshold:
            return RetrievalGrade.AMBIGUOUS
        return RetrievalGrade.INCORRECT

    def evaluate(
        self,
        query: str,
        documents: Sequence[DocumentChunk],
    ) -> EvaluationVerdict:
        """Score all candidate documents and return an aggregate EvaluationVerdict."""
        if not documents or not query.strip():
            return EvaluationVerdict(
                overall_grade=RetrievalGrade.INCORRECT,
                best_document=None,
                scored_documents=[],
            )

        pairs = [[query, doc.text] for doc in documents]
        raw_scores = np.asarray(self.model.predict(pairs), dtype=float)
        best_idx = int(np.argmax(raw_scores))
        overall_grade = self.label(float(raw_scores[best_idx]))

        scored_docs = [
            ScoredDocument(
                document=doc,
                score=float(score),
                grade=self.label(float(score)),
            )
            for doc, score in zip(documents, raw_scores)
        ]

        return EvaluationVerdict(
            overall_grade=overall_grade,
            best_document=documents[best_idx],
            scored_documents=scored_docs,
        )
