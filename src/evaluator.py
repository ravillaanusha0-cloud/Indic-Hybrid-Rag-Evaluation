import json
import time

from pathlib import Path
from statistics import mean

import numpy as np

from src.chunker import chunk_document
from src.retriever import HybridRetriever


EVAL_SET = [
    {
        "query": "What is UPI instant payment?",
        "expected_doc_id": "doc_en_1",
        "language": "en",
    },
    {
        "query": "NPCI తక్షణ చెల్లింపు",
        "expected_doc_id": "doc_te_1",
        "language": "te",
    },
    {
        "query": "NPCI ತ್ವರಿತ ಪಾವತಿ",
        "expected_doc_id": "doc_kn_1",
        "language": "kn",
    },
    {
        "query": "एनपीसीआई त्वरित भुगतान",
        "expected_doc_id": "doc_hi_1",
        "language": "hi",
    },
]


def run_evaluation(top_k: int = 2):

    if top_k <= 0:
        raise ValueError("top_k must be positive")

    root = Path(__file__).resolve().parent.parent
    data_path = root / "data" / "sample_docs.json"

    docs = json.loads(
        data_path.read_text(encoding="utf-8")
    )

    chunks = [
        chunk
        for document in docs
        for chunk in chunk_document(document)
    ]

    retriever = HybridRetriever()
    retriever.index(chunks)

    hits = 0
    reciprocal_ranks = []
    latencies = []
    language_results = {}

    for item in EVAL_SET:
        start = time.perf_counter()

        results = retriever.retrieve(
            item["query"],
            top_k=top_k,
        )

        latency = (time.perf_counter() - start) * 1000
        latencies.append(latency)

        result_ids = [
            chunk["doc_id"]
            for chunk, _ in results
        ]

        expected = item["expected_doc_id"]

        if expected in result_ids:
            hits += 1
            reciprocal_rank = 1 / (
                result_ids.index(expected) + 1
            )
        else:
            reciprocal_rank = 0.0

        reciprocal_ranks.append(reciprocal_rank)

        language_results[item["language"]] = {
            "hit": expected in result_ids,
            "reciprocal_rank": round(reciprocal_rank, 3),
            "latency_ms": round(latency, 2),
        }

    return {
        "queries": len(EVAL_SET),
        "recall_at_k": round(hits / len(EVAL_SET), 3),
        "mrr": round(mean(reciprocal_ranks), 3),
        "p95_latency_ms": round(
            float(np.percentile(latencies, 95)), 2
        ),
        "language_results": language_results,
    }


if __name__ == "__main__":
    print(json.dumps(run_evaluation(), indent=2))
