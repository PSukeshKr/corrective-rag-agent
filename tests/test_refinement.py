"""Unit tests for KnowledgeRefinement."""

from typing import Sequence

from models.schemas import DocumentChunk
from refinement.knowledge_refine import KnowledgeRefinement


class SentenceScorer:
    def predict(self, sentences: Sequence[Sequence[str]]) -> list[float]:
        return [2.5 if "eiffel" in pair[1].lower() else -3.0 for pair in sentences]


def test_refinement_keeps_only_relevant_strips() -> None:
    doc = (
        "The weather in London is often rainy. "
        "The Eiffel Tower is located in Paris, France. "
        "Bananas are rich in potassium."
    )
    refiner = KnowledgeRefinement(evaluator_model=SentenceScorer(), threshold=-1.0)
    res = refiner.refine("Where is the Eiffel Tower?", doc)

    assert res.total_sentences == 3
    assert res.kept_strips == ["The Eiffel Tower is located in Paris, France."]
    assert res.refined_context == "The Eiffel Tower is located in Paris, France."


def test_refinement_fallback_and_deduplication() -> None:
    class AllLowScorer:
        def predict(self, sentences: Sequence[Sequence[str]]) -> list[float]:
            return [-5.0 if idx == 0 else -2.0 for idx, _ in enumerate(sentences)]

    refiner = KnowledgeRefinement(evaluator_model=AllLowScorer(), threshold=-1.0)
    docs = [
        DocumentChunk(id="1", text="First irrelevant sentence. Second slightly better sentence."),
        DocumentChunk(id="2", text="First irrelevant sentence. Second slightly better sentence."),
    ]
    res = refiner.refine_multiple("query", docs)
    assert res.kept_strips == ["Second slightly better sentence."]
