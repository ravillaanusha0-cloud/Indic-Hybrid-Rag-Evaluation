from fastapi.testclient import TestClient

from app.main import app
from src.chunker import chunk_document
from src.retriever import HybridRetriever
from src.evaluator import run_evaluation


client = TestClient(app)


def test_root():
    response = client.get("/")
    assert response.status_code == 200


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["indexed"] is True
    assert response.json()["indexed_chunks"] >= 4


def test_english_query():
    response = client.post(
        "/query",
        json={
            "query": "What is UPI instant payment?",
            "top_k": 2,
        },
    )

    assert response.status_code == 200
    assert response.json()["citations"][0]["doc_id"] == "doc_en_1"


def test_telugu_query():
    response = client.post(
        "/query",
        json={
            "query": "NPCI తక్షణ చెల్లింపు",
            "top_k": 2,
        },
    )

    assert response.status_code == 200
    assert response.json()["citations"][0]["doc_id"] == "doc_te_1"


def test_kannada_query():
    response = client.post(
        "/query",
        json={
            "query": "NPCI ತ್ವರಿತ ಪಾವತಿ",
            "top_k": 2,
        },
    )

    assert response.status_code == 200
    assert response.json()["citations"][0]["doc_id"] == "doc_kn_1"


def test_hindi_query():
    response = client.post(
        "/query",
        json={
            "query": "एनपीसीआई त्वरित भुगतान",
            "top_k": 2,
        },
    )

    assert response.status_code == 200
    assert response.json()["citations"][0]["doc_id"] == "doc_hi_1"


def test_empty_query_rejected():
    response = client.post(
        "/query",
        json={"query": "   ", "top_k": 2},
    )

    assert response.status_code == 422


def test_invalid_top_k_rejected():
    response = client.post(
        "/query",
        json={"query": "UPI", "top_k": 0},
    )

    assert response.status_code == 422


def test_chunker_validation():
    try:
        chunk_document({"id": "test", "text": ""})
        assert False
    except ValueError:
        assert True


def test_empty_retriever():
    retriever = HybridRetriever()

    assert retriever.retrieve("UPI") == []


def test_evaluator_metrics():
    metrics = run_evaluation(top_k=2)

    assert metrics["queries"] == 4
    assert 0 <= metrics["recall_at_k"] <= 1
    assert 0 <= metrics["mrr"] <= 1
    assert metrics["p95_latency_ms"] >= 0

    assert set(metrics["language_results"]) == {
        "en", "te", "kn", "hi"
    }
