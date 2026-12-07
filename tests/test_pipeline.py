"""Unit tests for the stateful CRAGPipeline and bounded retry loop."""

from typing import Sequence

import pytest

from evaluator.retrieval_eval import RetrievalEvaluator
from models.schemas import CRAGConfig, DocumentChunk, RetrievalGrade
from pipeline.crag import CRAGPipeline
from refinement.knowledge_refine import KnowledgeRefinement
from web_search.fallback import WebSearchFallback, WebSearchResult


class FakeHybridRetriever:
    def __init__(self, mapping: dict[str, list[DocumentChunk]]) -> None:
        self._mapping = mapping
        self.queries_seen: list[str] = []

    def build_index(self, documents: Sequence[str]) -> None:
        return None

    def retrieve(self, query: str, top_k: int = 3) -> list[DocumentChunk]:
        self.queries_seen.append(query)
        return self._mapping.get(query, [])[:top_k]


class QueryAwareCrossEncoder:
    def predict(self, sentences: Sequence[Sequence[str]]) -> list[float]:
        scores = []
        for query, doc in sentences:
            if "exact_match" in doc:
                scores.append(4.0)
            elif "partial_match" in doc:
                scores.append(0.5)
            else:
                scores.append(-4.0)
        return scores


class FakeGenerator:
    def __init__(self, rewrites: list[str] | None = None) -> None:
        self._rewrites = list(rewrites or [])

    def generate(self, query: str, context: str, max_new_tokens: int = 256) -> str:
        return f"Answer({query}) from [{context}]"

    def rewrite_query(self, query: str, attempt: int = 1) -> str:
        if self._rewrites:
            return self._rewrites.pop(0)
        return query


def _make_pipeline(
    mapping: dict[str, list[DocumentChunk]],
    rewrites: list[str] | None = None,
    web_hits: list[WebSearchResult] | None = None,
    max_retries: int = 2,
) -> CRAGPipeline:
    ce = QueryAwareCrossEncoder()
    retriever = FakeHybridRetriever(mapping)
    evaluator = RetrievalEvaluator(model=ce)
    refinement = KnowledgeRefinement(evaluator_model=ce, threshold=-1.0)
    web_search = WebSearchFallback()
    web_search.search = lambda q: web_hits or []  # type: ignore[method-assign]
    generator = FakeGenerator(rewrites=rewrites)

    return CRAGPipeline(
        config=CRAGConfig(max_retries=max_retries),
        retriever=retriever,  # type: ignore[arg-type]
        evaluator=evaluator,
        refinement=refinement,
        web_search=web_search,
        generator=generator,
    )


def test_pipeline_correct_skips_retries_and_web_search() -> None:
    pipe = _make_pipeline({"q1": [DocumentChunk(id="1", text="exact_match document")]})
    state = pipe.run("q1")

    assert state.grade == RetrievalGrade.CORRECT
    assert state.attempt == 0
    assert state.final_context == "exact_match document"
    assert "USE_DIRECT_CONTEXT" in state.trace
    assert state.trace[-1] == "GENERATE"


def test_pipeline_bounded_retry_recovers_from_ambiguous_to_correct() -> None:
    pipe = _make_pipeline(
        mapping={
            "vague q": [DocumentChunk(id="1", text="partial_match doc.")],
            "refined q": [DocumentChunk(id="2", text="exact_match doc.")],
        },
        rewrites=["refined q"],
        max_retries=2,
    )
    state = pipe.run("vague q")

    assert state.attempt == 1
    assert state.rewritten_queries == ["refined q"]
    assert state.grade == RetrievalGrade.CORRECT
    assert state.final_context == "exact_match doc."


def test_pipeline_ambiguous_after_retries_runs_refinement() -> None:
    doc = "partial_match sentence is kept. unrelated filler sentence is dropped."
    pipe = _make_pipeline(
        mapping={
            "q": [DocumentChunk(id="1", text=doc)],
            "q_retry": [DocumentChunk(id="1", text=doc)],
        },
        rewrites=["q_retry"],
        max_retries=1,
    )
    state = pipe.run("q")

    assert state.attempt == 1
    assert state.grade == RetrievalGrade.AMBIGUOUS
    assert state.refinement is not None
    assert "partial_match sentence is kept." in state.final_context
    assert "unrelated filler" not in state.final_context


def test_pipeline_incorrect_exhausts_retries_and_uses_web_fallback() -> None:
    pipe = _make_pipeline(
        mapping={
            "unknown": [DocumentChunk(id="1", text="irrelevant")],
            "unknown_1": [DocumentChunk(id="1", text="irrelevant")],
            "unknown_2": [DocumentChunk(id="1", text="irrelevant")],
        },
        rewrites=["unknown_1", "unknown_2", "unknown_3"],
        web_hits=[WebSearchResult(text="Web answer snippet", title="Web", url="https://a.b")],
        max_retries=2,
    )
    state = pipe.run("unknown")

    assert state.attempt == 2
    assert state.grade == RetrievalGrade.INCORRECT
    assert state.final_context == "Web answer snippet"
    assert "WEB_SEARCH(hits=1)" in state.trace


def test_pipeline_empty_query_raises() -> None:
    pipe = _make_pipeline({})
    with pytest.raises(ValueError):
        pipe.run("   ")
