"""Unit tests for Pydantic v2 schemas."""

import pytest
from pydantic import ValidationError

from models.schemas import (
    CRAGConfig,
    CRAGState,
    DocumentChunk,
    RetrievalGrade,
)


def test_crag_config_defaults_and_validation() -> None:
    cfg = CRAGConfig()
    assert cfg.rrf_k == 60
    assert cfg.max_retries == 2
    assert cfg.llm_backend == "gemini"

    with pytest.raises(ValidationError):
        CRAGConfig(rrf_k=0)

    with pytest.raises(ValidationError):
        CRAGConfig(max_retries=-1)


def test_document_chunk_and_state_defaults() -> None:
    doc = DocumentChunk(text="Paris is the capital of France.", score=0.95)
    assert doc.source == "hybrid"
    state = CRAGState(original_query="Capital?", active_query="Capital?")
    assert state.attempt == 0
    assert state.grade is None
    assert RetrievalGrade.CORRECT.value == "CORRECT"
