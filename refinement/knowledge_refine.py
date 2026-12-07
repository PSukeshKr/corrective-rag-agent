"""Sentence-level knowledge refinement (decompose-then-recompose) for AMBIGUOUS docs."""

from __future__ import annotations

import re
from typing import Sequence

import numpy as np

from evaluator.retrieval_eval import CrossEncoderModel
from models.schemas import DocumentChunk, RefinementResult


class KnowledgeRefinement:
    """Filters documents down to relevant sentence-level knowledge strips."""

    def __init__(
        self,
        evaluator_model: CrossEncoderModel | None = None,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        threshold: float = -1.0,
    ) -> None:
        self._model = evaluator_model
        self.model_name = model_name
        self.threshold = threshold

    @property
    def model(self) -> CrossEncoderModel:
        """Reuse the evaluator's CrossEncoder or lazy-load one if none was supplied."""
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return self._model

    @staticmethod
    def split_sentences(text: str) -> list[str]:
        """Split a passage into non-trivial sentence strips."""
        parts = re.split(r"(?<=[.!?])\s+", text.strip())
        return [s.strip() for s in parts if len(s.strip()) > 10]

    def refine(self, query: str, document: str) -> RefinementResult:
        """Keep only sentences relevant to the query; fall back to top sentence if none pass."""
        cleaned = document.strip()
        if not cleaned:
            return RefinementResult(refined_context="", kept_strips=[], total_sentences=0)

        sents = self.split_sentences(cleaned)
        if len(sents) <= 1:
            strips = sents if sents else [cleaned]
            return RefinementResult(
                refined_context=" ".join(strips),
                kept_strips=strips,
                total_sentences=len(strips),
            )

        scores = np.asarray(self.model.predict([[query, s] for s in sents]), dtype=float)
        kept = [s for s, sc in zip(sents, scores) if sc > self.threshold]
        if not kept:
            kept = [sents[int(np.argmax(scores))]]

        return RefinementResult(
            refined_context=" ".join(kept),
            kept_strips=kept,
            total_sentences=len(sents),
        )

    def refine_multiple(
        self,
        query: str,
        documents: Sequence[DocumentChunk],
    ) -> RefinementResult:
        """Refine multiple documents and deduplicate strips while preserving order."""
        seen: set[str] = set()
        unique_strips: list[str] = []
        total_sentences = 0

        for doc in documents:
            res = self.refine(query, doc.text)
            total_sentences += res.total_sentences
            for strip in res.kept_strips:
                if strip not in seen:
                    seen.add(strip)
                    unique_strips.append(strip)

        return RefinementResult(
            refined_context=" ".join(unique_strips),
            kept_strips=unique_strips,
            total_sentences=total_sentences,
        )
