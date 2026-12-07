# Corrective RAG Agent (`CRAG`)

A modular, stateful **Corrective Retrieval-Augmented Generation (CRAG)** implementation in Python, featuring **Hybrid Retrieval (BM25 + Dense + Reciprocal Rank Fusion)**, **Cross-Encoder retrieval grading**, **bounded query-rewriting retries**, **sentence-level knowledge refinement**, **DuckDuckGo web fallback**, and **Pydantic v2** state schemas.

Based on *Corrective Retrieval Augmented Generation* (Yan et al., ICLR 2024).

## Architecture

```mermaid
flowchart TD
    Q["User Query"] --> R["Hybrid Retriever (BM25 + Dense + RRF)"]
    R --> E["Retrieval Evaluator (CrossEncoder)"]
    E -->|CORRECT| D["Use Best Document Directly"]
    E -->|AMBIGUOUS / INCORRECT & retries left| RW["Rewrite Query (Bounded Retry)"]
    RW --> R
    E -->|AMBIGUOUS & retries exhausted| KR["Knowledge Refinement (Sentence Strips)"]
    E -->|INCORRECT & retries exhausted| WS["Web Search Fallback (DuckDuckGo)"]
    D --> G["LLM Generator (Gemini / Ollama / Flan-T5)"]
    KR --> G
    WS --> G
    G --> A["Final Grounded Answer + State Trace"]
```

## Project Structure

```text
corrective-rag-agent/
├── models/
│   └── schemas.py             # Pydantic v2 models (CRAGConfig, CRAGState, DocumentChunk, etc.)
├── retriever/
│   ├── dense.py               # SentenceTransformer + L2-normalized FAISS IndexFlatIP
│   ├── bm25.py                # rank_bm25 lexical retrieval
│   └── hybrid.py              # Reciprocal Rank Fusion (RRF) merging dense + BM25
├── evaluator/
│   └── retrieval_eval.py      # CrossEncoder ("cross-encoder/ms-marco-MiniLM-L-6-v2") grading
├── refinement/
│   └── knowledge_refine.py    # Sentence-level decompose-then-recompose strip filtering
├── web_search/
│   └── fallback.py            # DuckDuckGo web search fallback
├── generator/
│   └── llm.py                 # Gemini API, local Ollama, and local Flan-T5 backends
├── pipeline/
│   └── crag.py                # Stateful CRAG execution loop with bounded retries
├── evaluation/
│   └── metrics.py             # Exact Match, ROUGE-L, and optional BERTScore
├── tests/                     # Fast, deterministic pytest unit tests
├── main.py                    # CLI entry point & CSV/JSON/TXT dataset loader
├── pyproject.toml
└── requirements.txt
```

## Setup

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

If using the Gemini backend, set your API key:

```bash
cp .env.example .env
# Export GOOGLE_API_KEY="your-key"
```

## Usage

Run with the built-in sample corpus:

```bash
python main.py --query "Where is the Eiffel Tower and when was it built?" --backend gemini
```

Run with a custom `.csv` (must have a `text` column), `.json`, or `.txt` corpus, or with local Ollama / Flan-T5:

```bash
python main.py --dataset data.csv --query "Your question" --backend ollama --model llama3.2
python main.py --query "Who created Python?" --backend flan-t5 --max-retries 2
```

## Running Tests

The unit test suite uses deterministic test doubles for external ML models and network calls so it runs fast and offline:

```bash
pytest -v
```
