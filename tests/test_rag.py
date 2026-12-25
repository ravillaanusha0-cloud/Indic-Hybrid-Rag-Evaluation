from fastapi.testclient import TestClient
from app.main import app
from src.evaluator import run_evaluation

client = TestClient(app)

def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["indexed_chunks"] >= 4

def test_multilingual_query():
    res = client.post("/query", json={"query": "NPCI తక్షణ చెల్లింపు", "top_k": 2})
    assert res.status_code == 200
    body = res.json()
    assert len(body["citations"]) > 0
    assert body["citations"][0]["doc_id"] == "doc_te_1"

def test_evaluator_metrics():
    metrics = run_evaluation(top_k=2)
    assert metrics["recall_at_k"] >= 0.75
    assert metrics["mrr"] > 0
