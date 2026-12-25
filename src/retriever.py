from typing import List, Dict, Tuple
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class HybridRetriever:
    """Hybrid BM25 + Character/Word TF-IDF Dense Proxy Retriever with RRF."""

    def __init__(self, rrf_k: int = 60):
        self.rrf_k = rrf_k
        self.chunks: List[Dict[str, str]] = []
        self.bm25 = None
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
        self.dense_matrix = None

    def index(self, chunks: List[Dict[str, str]]) -> None:
        self.chunks = chunks
        tokenized = [c["text"].lower().split() for c in chunks]
        self.bm25 = BM25Okapi(tokenized)
        texts = [f"{c.get('title', '')} {c['text']}" for c in chunks]
        self.dense_matrix = self.vectorizer.fit_transform(texts)

    def retrieve(self, query: str, top_k: int = 3) -> List[Tuple[Dict[str, str], float]]:
        if not self.chunks or self.bm25 is None or self.dense_matrix is None:
            return []

        bm25_scores = self.bm25.get_scores(query.lower().split())
        bm25_rank = np.argsort(bm25_scores)[::-1]

        q_vec = self.vectorizer.transform([query])
        dense_scores = cosine_similarity(q_vec, self.dense_matrix).flatten()
        dense_rank = np.argsort(dense_scores)[::-1]

        rrf_scores: Dict[int, float] = {}
        for rank, idx in enumerate(bm25_rank):
            rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (self.rrf_k + rank + 1)
        for rank, idx in enumerate(dense_rank):
            rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (self.rrf_k + rank + 1)

        ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [(self.chunks[idx], round(score, 6)) for idx, score in ranked]
