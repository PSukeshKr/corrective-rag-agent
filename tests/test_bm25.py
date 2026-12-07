"""Unit tests for BM25Retriever."""

from retriever.bm25 import BM25Retriever


def test_bm25_ranks_exact_keyword_match_first() -> None:
    docs = [
        "The Eiffel Tower is in Paris, France.",
        "Python was created by Guido van Rossum.",
        "Marie Curie won two Nobel Prizes.",
    ]
    retriever = BM25Retriever()
    retriever.build_index(docs)

    results = retriever.retrieve("Who created Python?", top_k=2)
    assert len(results) == 2
    assert "Python" in results[0].text
    assert results[0].source == "bm25"


def test_bm25_handles_empty_corpus_and_empty_query() -> None:
    retriever = BM25Retriever()
    retriever.build_index([])
    assert retriever.retrieve("anything") == []

    retriever.build_index(["Hello world document."])
    assert retriever.retrieve("   ") == []
    assert retriever.retrieve("hello", top_k=0) == []
