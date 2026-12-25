import json
from pathlib import Path
from typing import List
from fastapi import FastAPI
from pydantic import BaseModel
from src.chunker import chunk_document
from src.retriever import HybridRetriever
from src.generator import synthesize_answer, RAGResponse
from src.evaluator import run_evaluation

app = FastAPI(title="Indic-Aware Hybrid RAG API", version="1.0.0")
retriever = HybridRetriever()

def _load_default_docs():
    data_path = Path(__file__).resolve().parent.parent / "data" / "sample_docs.json"
    if data_path.exists():
        docs = json.loads(data_path.read_text(encoding="utf-8"))
        chunks = [ch for d in docs for ch in chunk_document(d)]
        retriever.index(chunks)

_load_default_docs()

class DocumentIn(BaseModel):
    id: str
    lang: str = "en"
    title: str = ""
    text: str

class QueryIn(BaseModel):
    query: str
    top_k: int = 3

@app.get("/health")
def health():
    return {"status": "ok", "indexed_chunks": len(retriever.chunks)}

@app.post("/ingest")
def ingest(docs: List[DocumentIn]):
    chunks = [ch for d in docs for ch in chunk_document(d.model_dump())]
    retriever.index(chunks)
    return {"ingested_docs": len(docs), "indexed_chunks": len(chunks)}

@app.post("/query", response_model=RAGResponse)
def query_rag(payload: QueryIn):
    results = retriever.retrieve(payload.query, top_k=payload.top_k)
    return synthesize_answer(payload.query, results)

@app.get("/evaluate")
def evaluate():
    return run_evaluation(top_k=2)
