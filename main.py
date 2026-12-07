"""CLI entry point and dataset loader for the Corrective RAG agent."""

from __future__ import annotations

import argparse
import csv
import json
import os
from typing import Sequence

from models.schemas import CRAGConfig
from pipeline.crag import CRAGPipeline

DEFAULT_CORPUS: list[str] = [
    (
        "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, "
        "France. It was constructed from 1887 to 1889 as the centerpiece of the 1889 World's Fair."
    ),
    (
        "Albert Einstein was a German-born theoretical physicist who developed the theory of "
        "relativity, one of the two pillars of modern physics alongside quantum mechanics."
    ),
    (
        "Python is a high-level, general-purpose programming language. Its design philosophy "
        "emphasizes code readability. It was created by Guido van Rossum and first released in 1991."
    ),
    (
        "The Amazon River in South America is the largest river by discharge volume of water in "
        "the world. It flows through Brazil, Peru, and Colombia."
    ),
    (
        "The Great Wall of China is a series of fortifications built across the northern borders "
        "of ancient Chinese states. It stretches over 13,000 miles."
    ),
    (
        "Marie Curie was a Polish and naturalised-French physicist and chemist who conducted "
        "pioneering research on radioactivity. She was the first woman to win a Nobel Prize."
    ),
    (
        "The human brain contains approximately 86 billion neurons. Each neuron can connect to "
        "up to 10,000 other neurons, passing signals via synapses."
    ),
    (
        "The speed of light in vacuum is exactly 299,792,458 metres per second "
        "(approximately 300,000 km/s or 186,000 miles per second)."
    ),
]


def load_custom_dataset(filepath: str) -> list[str]:
    """Load documents from a CSV ('text' column), JSON, or TXT file."""
    ext = os.path.splitext(filepath)[-1].lower()

    if ext == ".csv":
        with open(filepath, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None or "text" not in reader.fieldnames:
                raise ValueError("CSV must contain a 'text' column.")
            return [row["text"].strip() for row in reader if row.get("text", "").strip()]

    if ext == ".json":
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError("JSON dataset must be a list of strings or objects with 'text'.")
        if not data:
            return []
        if isinstance(data[0], str):
            return [item.strip() for item in data if isinstance(item, str) and item.strip()]
        return [
            item["text"].strip()
            for item in data
            if isinstance(item, dict) and isinstance(item.get("text"), str) and item["text"].strip()
        ]

    if ext == ".txt":
        with open(filepath, "r", encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]

    raise ValueError(f"Unsupported file type: {ext}. Expected .csv, .json, or .txt.")


def run_cli(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and run the Corrective RAG pipeline."""
    parser = argparse.ArgumentParser(
        description="Corrective RAG (CRAG) Agent with Hybrid Retrieval & Bounded Retries"
    )
    parser.add_argument(
        "--query",
        type=str,
        default="Where is the Eiffel Tower and when was it built?",
        help="Question to answer.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Optional path to .csv, .json, or .txt document corpus.",
    )
    parser.add_argument(
        "--backend",
        choices=["gemini", "ollama", "flan-t5"],
        default="gemini",
        help="LLM generation backend (default: gemini).",
    )
    parser.add_argument("--model", type=str, default=None, help="Override LLM model name.")
    parser.add_argument("--top-k", type=int, default=3, help="Documents to retrieve.")
    parser.add_argument("--max-retries", type=int, default=2, help="Max query-rewrite retries.")
    args = parser.parse_args(argv)

    docs = load_custom_dataset(args.dataset) if args.dataset else DEFAULT_CORPUS
    config = CRAGConfig(
        top_k=args.top_k,
        max_retries=args.max_retries,
        llm_backend=args.backend,
        llm_model=args.model,
    )
    pipeline = CRAGPipeline(config=config)
    pipeline.load_documents(docs)

    state = pipeline.run(args.query)
    print(f"Query    : {state.original_query}")
    print(f"Grade    : {state.grade.value if state.grade else 'N/A'}")
    print(f"Retries  : {state.attempt}")
    print(f"Trace    : {' -> '.join(state.trace)}")
    print(f"Answer   : {state.answer}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli())
