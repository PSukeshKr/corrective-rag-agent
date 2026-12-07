"""Evaluation metrics (Exact Match, ROUGE-L, optional BERTScore) for CRAG benchmarks."""

from __future__ import annotations

import re
from typing import Sequence

import numpy as np


def _normalize_text(text: str) -> str:
    """Lowercase, strip punctuation/extra whitespace for fair Exact Match comparison."""
    cleaned = re.sub(r"[^\w\s]", "", text.lower())
    return " ".join(cleaned.split())


def exact_match(prediction: str, reference: str) -> float:
    """Return 1.0 if normalized prediction matches reference, else 0.0."""
    return float(_normalize_text(prediction) == _normalize_text(reference))


def rouge_l_score(prediction: str, reference: str) -> float:
    """Compute ROUGE-L F1 score between prediction and reference."""
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return float(scorer.score(reference, prediction)["rougeL"].fmeasure)


def evaluate_predictions(
    system_name: str,
    predictions: Sequence[str],
    references: Sequence[str],
    include_bertscore: bool = False,
) -> dict[str, float | str]:
    """Compute aggregate Exact Match, ROUGE-L, and optional BERTScore percentages."""
    if len(predictions) != len(references):
        raise ValueError("predictions and references must have the same length.")
    if not predictions:
        raise ValueError("predictions must not be empty.")

    em = float(np.mean([exact_match(p, r) for p, r in zip(predictions, references)])) * 100.0
    rouge = (
        float(np.mean([rouge_l_score(p, r) for p, r in zip(predictions, references)]))
        * 100.0
    )

    result: dict[str, float | str] = {
        "System": system_name,
        "EM": round(em, 2),
        "ROUGE-L": round(rouge, 2),
    }

    if include_bertscore:
        from bert_score import score as bert_score_fn

        _, _, f1 = bert_score_fn(list(predictions), list(references), lang="en", verbose=False)
        result["BERTScore"] = round(float(f1.mean().item()) * 100.0, 2)

    return result
