"""Stateful Corrective RAG (CRAG) pipeline with bounded query-rewriting retries."""

from __future__ import annotations

import logging
from typing import Sequence

from evaluator.retrieval_eval import RetrievalEvaluator
from generator.llm import BaseGenerator, LLMGenerator
from models.schemas import CRAGConfig, CRAGState, RetrievalGrade
from refinement.knowledge_refine import KnowledgeRefinement
from retriever.hybrid import HybridRetriever
from web_search.fallback import WebSearchFallback

logger = logging.getLogger(__name__)


class CRAGPipeline:
    """Orchestrates Hybrid Retrieval, CrossEncoder Grading, Bounded Retries, and Generation."""

    def __init__(
        self,
        config: CRAGConfig | None = None,
        retriever: HybridRetriever | None = None,
        evaluator: RetrievalEvaluator | None = None,
        refinement: KnowledgeRefinement | None = None,
        web_search: WebSearchFallback | None = None,
        generator: BaseGenerator | None = None,
    ) -> None:
        self.config = config or CRAGConfig()
        self.retriever = retriever or HybridRetriever(
            k=self.config.rrf_k,
            dense_model_name=self.config.dense_model_name,
        )
        self.evaluator = evaluator or RetrievalEvaluator(
            model_name=self.config.cross_encoder_model_name,
            correct_threshold=self.config.correct_threshold,
            incorrect_threshold=self.config.incorrect_threshold,
        )
        self.refinement = refinement or KnowledgeRefinement(
            evaluator_model=None,
            model_name=self.config.cross_encoder_model_name,
            threshold=self.config.refinement_threshold,
        )
        self.web_search = web_search or WebSearchFallback(
            max_results=self.config.web_max_results,
        )
        self.generator: BaseGenerator = generator or LLMGenerator(
            backend=self.config.llm_backend,
            model_name=self.config.llm_model,
        )

    def load_documents(self, documents: Sequence[str]) -> None:
        """Index a corpus into both dense and BM25 retrievers."""
        self.retriever.build_index(documents)

    def run(
        self,
        query: str,
        top_k: int | None = None,
        max_retries: int | None = None,
    ) -> CRAGState:
        """Execute the bounded Corrective RAG state machine for a single query."""
        if not query or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        k = top_k if top_k is not None else self.config.top_k
        retries = max_retries if max_retries is not None else self.config.max_retries

        state = CRAGState(
            original_query=query.strip(),
            active_query=query.strip(),
            max_retries=retries,
        )

        while True:
            retrieved = self.retriever.retrieve(state.active_query, top_k=k)
            state.retrieved_docs = retrieved
            state.trace.append(f"RETRIEVE(attempt={state.attempt}, docs={len(retrieved)})")

            verdict = self.evaluator.evaluate(state.active_query, retrieved)
            state.grade = verdict.overall_grade
            state.scored_docs = verdict.scored_documents
            state.trace.append(f"EVALUATE->{verdict.overall_grade.value}")

            if verdict.overall_grade == RetrievalGrade.CORRECT:
                state.final_context = (
                    verdict.best_document.text if verdict.best_document else ""
                )
                state.trace.append("USE_DIRECT_CONTEXT")
                break

            if state.attempt >= state.max_retries:
                break

            rewritten = self.generator.rewrite_query(
                state.active_query, attempt=state.attempt + 1
            ).strip()
            if (
                not rewritten
                or rewritten == state.active_query
                or rewritten in state.rewritten_queries
            ):
                state.trace.append("REWRITE_SKIPPED(unchanged)")
                break

            state.attempt += 1
            state.rewritten_queries.append(rewritten)
            state.active_query = rewritten
            state.trace.append(f"REWRITE_QUERY->{rewritten}")

        if state.grade == RetrievalGrade.AMBIGUOUS:
            # Share already-loaded CrossEncoder model to avoid duplicate memory usage.
            if self.refinement._model is None:
                self.refinement._model = self.evaluator._model
            refinement_res = self.refinement.refine_multiple(
                state.active_query, state.retrieved_docs
            )
            state.refinement = refinement_res
            state.final_context = refinement_res.refined_context
            state.trace.append(
                f"KNOWLEDGE_REFINEMENT(strips={len(refinement_res.kept_strips)})"
            )
        elif state.grade == RetrievalGrade.INCORRECT:
            web_hits = self.web_search.search(state.active_query)
            state.web_results = web_hits
            state.final_context = " ".join(hit.text for hit in web_hits[:3])
            state.trace.append(f"WEB_SEARCH(hits={len(web_hits)})")

        state.answer = self.generator.generate(state.original_query, state.final_context)
        state.trace.append("GENERATE")
        logger.debug("CRAG trace for %r: %s", state.original_query, state.trace)
        return state
