# Indic-Aware Hybrid RAG & Evaluation Assistant

Production-style Retrieval-Augmented Generation (RAG) API supporting multilingual queries across **English, Telugu, Kannada, and Hindi** with **Hybrid Search (BM25 + Dense Vector)**, **Pydantic-validated structured outputs**, and an automated **evaluation harness** (Recall@K, Faithfulness proxy, P95 latency).

## Architecture
- `src/chunker.py`: Multilingual sentence/window chunker with overlap.
- `src/retriever.py`: Hybrid BM25 + dense vector retriever using Reciprocal Rank Fusion (RRF).
- `src/generator.py`: Grounded answer synthesizer with Pydantic structured schema.
- `src/evaluator.py`: Automated evaluation script computing Recall@K, MRR, and P95 latency.
- `app/main.py`: FastAPI REST API (`/health`, `/ingest`, `/query`, `/evaluate`).
- `tests/test_rag.py`: `pytest` unit & API integration tests.

## Quickstart
```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

## Run Evaluation Harness
```bash
python -m src.evaluator
```

## Run Tests
```bash
pytest -v
```

## Docker
```bash
docker build -t indic-hybrid-rag .
docker run -p 8000:8000 indic-hybrid-rag
```
