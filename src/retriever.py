from collections import Counter
from typing import Dict, List, Tuple
import math
import numpy as np
from rank_bm25 import BM25Okapi


def _char_ngrams(text: str, n_min: int = 2, n_max: int = 4) -> Counter:
    cleaned = " ".join(text.lower().split())
    padded = f" {cleaned} "
    counts: Counter = Counter()
    for n in range(n_min, n_max + 1):
        if len(padded) >= n:
            for i in range(len(padded) - n + 1):
                counts[padded[i : i + n]] += 1
    return counts


class HybridRetriever:
    """Hybrid BM25 + Character N-Gram Cosine Retriever with RRF."""

    def __init__(self, rrf_k: int = 60):
        self.rrf_k = rrf_k
        self.chunks: List[Dict[str, str]] = []
        self.bm25 = None
        self._doc_vectors: List[Tuple[Dict[str, float], float]] = []

    def index(self, chunks: List[Dict[str, str]]) -> None:
        self.chunks = chunks
        tokenized = [c["text"].lower().split() for c in chunks]
        self.bm25 = BM25Okapi(tokenized)

        n_docs = max(1, len(chunks))
        doc_counters = [
            _char_ngrams(f"{c.get('title', '')} {c['text']}") for c in chunks
        ]
        df: Counter = Counter()
        for cnt in doc_counters:
            for gram in cnt:
                df[gram] += 1

        idf = {
            gram: math.log((1.0 + n_docs) / (1.0 + freq)) + 1.0
            for gram, freq in df.items()
        }

        self._doc_vectors = []
        for cnt in doc_counters:
            weights = {g: (1.0 + math.log(tf)) * idf[g] for g, tf in cnt.items()}
            norm = math.sqrt(sum(v * v for v in weights.values())) or 1.0
            self._doc_vectors.append((weights, norm))

    def _dense_scores(self, query: str) -> np.ndarray:
        q_cnt = _char_ngrams(query)
        if not q_cnt or not self._doc_vectors:
            return np.zeros(len(self.chunks), dtype=float)
        q_weights = {g: float(tf) for g, tf in q_cnt.items()}
        q_norm = math.sqrt(sum(v * v for v in q_weights.values())) or 1.0

        scores = np.zeros(len(self.chunks), dtype=float)
        for i, (d_weights, d_norm) in enumerate(self._doc_vectors):
            dot = sum(v * d_weights[g] for g, v in q_weights.items() if g in d_weights)
            scores[i] = dot / (q_norm * d_norm)
        return scores

    def retrieve(self, query: str, top_k: int = 3) -> List[Tuple[Dict[str, str], float]]:
        if not self.chunks or self.bm25 is None:
            return []

        bm25_scores = self.bm25.get_scores(query.lower().split())
        bm25_rank = np.argsort(bm25_scores)[::-1]

        dense_scores = self._dense_scores(query)
        dense_rank = np.argsort(dense_scores)[::-1]

        rrf_scores: Dict[int, float] = {}
        for rank, idx in enumerate(bm25_rank):
            rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (self.rrf_k + rank + 1)
        for rank, idx in enumerate(dense_rank):
            rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (self.rrf_k + rank + 1)

        ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [(self.chunks[idx], round(score, 6)) for idx, score in ranked]