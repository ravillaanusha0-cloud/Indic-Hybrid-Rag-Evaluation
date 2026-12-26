
from fastapi.testclient import TestClient

from app.main import app
from src.chunker import chunk_document
from src.evaluator import run_evaluation
from src.retriever import HybridRetriever

client = TestClient(app)


def test_root():
    response = client.get("/")
    assert response.status_code == 200


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["indexed_chunks"] >= 4


def test_english_query():
    response = client.post(
        "/query",
        json={"query": "NPCI payment system", "top_k": 2},
    )
    assert response.status_code == 200
    assert len(response.json()["citations"]) > 0


def test_telugu_query():
    response = client.post(
        "/query",
        json={"query": "NPCI చెల్లింపు వ్యవస్థ", "top_k": 2},
    )
    assert response.status_code == 200
    body = response.json()
    assert len(body["citations"]) > 0
    assert body["citations"][0]["doc_id"] == "doc_te_1"


def test_kannada_query():
    response = client.post(
        "/query",
        json={"query": "NPCI ಪಾವತಿ ವ್ಯವಸ್ಥೆ", "top_k": 2},
    )
    assert response.status_code == 200
    assert len(response.json()["citations"]) > 0


def test_hindi_query():
    response = client.post(
        "/query",
        json={"query": "NPCI भुगतान प्रणाली", "top_k": 2},
    )
    assert response.status_code == 200
    assert len(response.json()["citations"]) > 0


def test_empty_query():
    response = client.post(
        "/query",
        json={"query": "", "top_k": 2},
    )
    assert response.status_code in (400, 422)


def test_invalid_top_k():
    response = client.post(
        "/query",
        json={"query": "NPCI", "top_k": 0},
    )
    assert response.status_code in (400, 422)


def test_chunker_validation():
    try:
        chunk_document(
            {"id": "test", "title": "Test", "text": ""},
            chunk_size=100,
            overlap=10,
        )
    except (ValueError, KeyError):
        return

    raise AssertionError("Empty document should be rejected")


def test_empty_retriever():
    retriever = HybridRetriever()
    results = retriever.retrieve("test query", top_k=2)
    assert results == []


def test_evaluator_metrics():
    metrics = run_evaluation(top_k=2)

    assert metrics["queries"] >= 4
    assert metrics["recall_at_k"] >= 0.75
    assert metrics["mrr"] > 0
    assert metrics["p95_latency_ms"] >= 0


def test_retriever_append_preserves_existing_documents():
    retriever = HybridRetriever()

    original_chunks = [
        {
            "id": "original_doc",
            "doc_id": "original_doc",
            "title": "Original Document",
            "text": "The original document discusses banking payments.",
            "lang": "en",
        }
    ]

    new_chunks = [
        {
            "id": "new_doc",
            "doc_id": "new_doc",
            "title": "New Document",
            "text": "Quantum computing uses quantum bits for computation.",
            "lang": "en",
        }
    ]

    retriever.index(original_chunks)
    retriever.index(new_chunks, append=True)

    assert len(retriever.chunks) == 2

    document_ids = {
        chunk["doc_id"]
        for chunk in retriever.chunks
    }

    assert "original_doc" in document_ids
    assert "new_doc" in document_ids

    original_results = retriever.retrieve(
        "banking payments",
        top_k=2,
    )

    new_results = retriever.retrieve(
        "quantum computing quantum bits",
        top_k=2,
    )

    assert original_results[0][0]["doc_id"] == "original_doc"
    assert new_results[0][0]["doc_id"] == "new_doc"
