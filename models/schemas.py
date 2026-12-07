"""Pydantic v2 schemas for the Corrective RAG (CRAG) pipeline."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class RetrievalGrade(str, Enum):
    """Cross-encoder relevance verdict for retrieved documents."""

    CORRECT = "CORRECT"
    AMBIGUOUS = "AMBIGUOUS"
    INCORRECT = "INCORRECT"


class DocumentChunk(BaseModel):
    """Normalized document unit passed across retrievers, evaluators, and state."""

    id: str = ""
    text: str
    score: float = 0.0
    source: Literal["dense", "bm25", "hybrid", "web"] = "hybrid"
    metadata: dict[str, Any] = Field(default_factory=dict)


class ScoredDocument(BaseModel):
    """A retrieved document paired with its CrossEncoder score and grade."""

    document: DocumentChunk
    score: float
    grade: RetrievalGrade


class EvaluationVerdict(BaseModel):
    """Aggregate verdict returned by the RetrievalEvaluator."""

    overall_grade: RetrievalGrade
    best_document: DocumentChunk | None = None
    scored_documents: list[ScoredDocument] = Field(default_factory=list)


class RefinementResult(BaseModel):
    """Output of sentence-level knowledge refinement (decompose-then-recompose)."""

    refined_context: str
    kept_strips: list[str] = Field(default_factory=list)
    total_sentences: int = 0


class WebSearchResult(BaseModel):
    """Normalized web search fallback entry."""

    text: str
    title: str = ""
    url: str = ""


class CRAGConfig(BaseModel):
    """Configuration for all Corrective RAG components and bounded retries."""

    dense_model_name: str = "all-MiniLM-L6-v2"
    cross_encoder_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    correct_threshold: float = 2.0
    incorrect_threshold: float = -2.0
    refinement_threshold: float = -1.0
    rrf_k: int = Field(default=60, ge=1)
    top_k: int = Field(default=3, ge=1)
    max_retries: int = Field(default=2, ge=0)
    web_max_results: int = Field(default=5, ge=1)
    llm_backend: Literal["gemini", "ollama", "flan-t5"] = "gemini"
    llm_model: str | None = None


class CRAGState(BaseModel):
    """Explicit state object tracked across the Corrective RAG state machine."""

    original_query: str
    active_query: str
    rewritten_queries: list[str] = Field(default_factory=list)
    attempt: int = 0
    max_retries: int = 2
    grade: RetrievalGrade | None = None
    retrieved_docs: list[DocumentChunk] = Field(default_factory=list)
    scored_docs: list[ScoredDocument] = Field(default_factory=list)
    refinement: RefinementResult | None = None
    web_results: list[WebSearchResult] = Field(default_factory=list)
    final_context: str = ""
    answer: str = ""
    trace: list[str] = Field(default_factory=list)
