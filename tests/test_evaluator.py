"""Unit tests for RetrievalEvaluator."""

from typing import Sequence

import pytest

from evaluator.retrieval_eval import RetrievalEvaluator
from models.schemas import DocumentChunk, RetrievalGrade


class FakeCrossEncoder:
    def __init__(self, scores: list[float]) -> None:
        self._scores = scores

    def predict(self, sentences: Sequence[Sequence[str]]) -> list[float]:
        return self._scores[: len(sentences)]


def test_evaluator_grades_correct_ambiguous_incorrect() -> None:
    docs = [
        DocumentChunk(id="1", text="low relevance"),
        DocumentChunk(id="2", text="high relevance"),
    ]

    ev_correct = RetrievalEvaluator(model=FakeCrossEncoder([-3.0, 3.5]))
    verdict = ev_correct.evaluate("query", docs)
    assert verdict.overall_grade == RetrievalGrade.CORRECT
    assert verdict.best_document is not None
    assert verdict.best_document.id == "2"

    ev_ambig = RetrievalEvaluator(model=FakeCrossEncoder([-2.5, 0.5]))
    assert ev_ambig.evaluate("query", docs).overall_grade == RetrievalGrade.AMBIGUOUS

    ev_inc = RetrievalEvaluator(model=FakeCrossEncoder([-4.0, -2.5]))
    assert ev_inc.evaluate("query", docs).overall_grade == RetrievalGrade.INCORRECT


def test_evaluator_empty_docs_and_invalid_thresholds() -> None:
    ev = RetrievalEvaluator(model=FakeCrossEncoder([]))
    verdict = ev.evaluate("query", [])
    assert verdict.overall_grade == RetrievalGrade.INCORRECT
    assert verdict.best_document is None

    with pytest.raises(ValueError):
        RetrievalEvaluator(correct_threshold=1.0, incorrect_threshold=1.0)
