
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.chunker import chunk_document
from src.retriever import HybridRetriever
from src.generator import synthesize_answer, RAGResponse
from src.evaluator import run_evaluation


app = FastAPI(
    title="Indic-Aware Hybrid RAG API",
    description=(
        "Multilingual retrieval and grounded extractive answers "
        "for English, Telugu, Kannada and Hindi."
    ),
    version="2.0.0",
)


retriever = HybridRetriever()


class DocumentIn(BaseModel):
    id: str = Field(min_length=1)
    lang: str = Field(default="en", min_length=2, max_length=10)
    title: str = ""
    text: str = Field(min_length=1)


class QueryIn(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=3, ge=1, le=10)


class IngestResponse(BaseModel):
    ingested_docs: int
    indexed_chunks: int


def load_default_docs():
    """Load the built-in multilingual sample documents."""

    data_path = (
        Path(__file__).resolve().parent.parent
        / "data"
        / "sample_docs.json"
    )

    docs = json.loads(data_path.read_text(encoding="utf-8"))

    chunks = [
        chunk
        for doc in docs
        for chunk in chunk_document(doc)
    ]

    # Initial index: replace any existing in-memory index.
    retriever.index(chunks)


load_default_docs()


@app.get("/")
def root():
    return {
        "message": "Indic Hybrid RAG API is running",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "indexed_chunks": len(retriever.chunks),
        "indexed": retriever.indexed,
    }


@app.post("/ingest", response_model=IngestResponse)
def ingest(docs: list[DocumentIn]):
    """Add new documents without replacing existing indexed documents."""

    if not docs:
        raise HTTPException(
            status_code=400,
            detail="At least one document is required.",
        )

    try:
        chunks = [
            chunk
            for doc in docs
            for chunk in chunk_document(doc.model_dump())
        ]

        if not chunks:
            raise HTTPException(
                status_code=422,
                detail="No valid chunks were generated.",
            )

        # Append new chunks to the existing retrieval index.
        retriever.index(chunks, append=True)

        return IngestResponse(
            ingested_docs=len(docs),
            indexed_chunks=len(chunks),
        )

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        )


@app.post("/query", response_model=RAGResponse)
def query_rag(payload: QueryIn):
    """Retrieve relevant documents and generate an extractive answer."""

    try:
        results = retriever.retrieve(
            payload.query,
            top_k=payload.top_k,
        )

        return synthesize_answer(
            payload.query,
            results,
        )

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        )


@app.get("/evaluate")
def evaluate():
    """Run the built-in multilingual retrieval evaluation."""

    return run_evaluation(top_k=2)
