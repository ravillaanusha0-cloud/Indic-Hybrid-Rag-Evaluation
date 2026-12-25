import json
import time
from pathlib import Path
import numpy as np
from src.chunker import chunk_document
from src.retriever import HybridRetriever
from src.generator import synthesize_answer

EVAL_SET = [
    {"query": "What is UPI instant payment?", "expected_doc_id": "doc_en_1"},
    {"query": "NPCI తక్షణ చెల్లింపు", "expected_doc_id": "doc_te_1"},
    {"query": "NPCI ತ್ವರಿತ ಪಾವತಿ", "expected_doc_id": "doc_kn_1"},
    {"query": "एनपीसीआई त्वरित भुगतान", "expected_doc_id": "doc_hi_1"},
]

def run_evaluation(top_k: int = 2):
    data_path = Path(__file__).resolve().parent.parent / "data" / "sample_docs.json"
    docs = json.loads(data_path.read_text(encoding="utf-8"))
    chunks = [ch for d in docs for ch in chunk_document(d)]

    retriever = HybridRetriever()
    retriever.index(chunks)

    hits = 0
    rr_sum = 0.0
    latencies_ms = []

    for item in EVAL_SET:
        t0 = time.perf_counter()
        results = retriever.retrieve(item["query"], top_k=top_k)
        _ = synthesize_answer(item["query"], results)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        doc_ids = [r[0]["doc_id"] for r in results]
        if item["expected_doc_id"] in doc_ids:
            hits += 1
            rr_sum += 1.0 / (doc_ids.index(item["expected_doc_id"]) + 1)

    metrics = {
        "queries": len(EVAL_SET),
        "recall_at_k": round(hits / len(EVAL_SET), 3),
        "mrr": round(rr_sum / len(EVAL_SET), 3),
        "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 2),
    }
    return metrics

if __name__ == "__main__":
    print(json.dumps(run_evaluation(), indent=2))
