
import math
import re

from collections import Counter
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list[str]:
    """Unicode-aware tokenization for Indic and Latin scripts."""
    return re.findall(r"[^\W_]+", text.casefold(), flags=re.UNICODE)


def char_ngrams(
    text: str,
    minimum: int = 2,
    maximum: int = 4,
) -> Counter:
    """Generate character n-gram frequency counts."""

    cleaned = " ".join(text.casefold().split())
    padded = f" {cleaned} "

    counts = Counter()

    for n in range(minimum, maximum + 1):
        for index in range(max(0, len(padded) - n + 1)):
            counts[padded[index:index + n]] += 1

    return counts


class HybridRetriever:
    """
    Hybrid multilingual lexical retrieval:
    1. BM25 word-token retrieval
    2. Character n-gram TF-IDF-style cosine similarity
    3. Reciprocal Rank Fusion (RRF)
    """

    def __init__(self, rrf_k: int = 60):
        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive")

        self.rrf_k = rrf_k
        self.chunks: list[dict[str, Any]] = []
        self.bm25 = None
        self.doc_vectors = []
        self.indexed = False

    def index(
        self,
        chunks: list[dict[str, Any]],
        append: bool = False,
    ) -> None:
        """
        Build the retrieval index.

        append=False replaces the current index.
        append=True adds new chunks to the current index.
        """

        incoming_chunks = list(chunks)

        if append:
            combined_chunks = self.chunks + incoming_chunks
        else:
            combined_chunks = incoming_chunks

        self.chunks = combined_chunks
        self.doc_vectors = []
        self.bm25 = None
        self.indexed = False

        if not self.chunks:
            return

        tokenized = [
            tokenize(chunk.get("text", ""))
            for chunk in self.chunks
        ]

        self.bm25 = BM25Okapi(tokenized)

        counters = [
            char_ngrams(
                f"{chunk.get('title', '')} {chunk.get('text', '')}"
            )
            for chunk in self.chunks
        ]

        document_frequency = Counter()

        for counter in counters:
            document_frequency.update(counter.keys())

        total_docs = len(counters)

        idf = {
            gram: math.log(
                (1 + total_docs) / (1 + frequency)
            ) + 1
            for gram, frequency in document_frequency.items()
        }

        for counter in counters:
            weights = {
                gram: (1 + math.log(count)) * idf[gram]
                for gram, count in counter.items()
            }

            norm = math.sqrt(
                sum(value ** 2 for value in weights.values())
            )

            self.doc_vectors.append((weights, norm or 1.0))

        self.indexed = True

    def _character_scores(self, query: str) -> np.ndarray:
        """Calculate character n-gram cosine similarity."""

        scores = np.zeros(len(self.chunks), dtype=float)

        query_counts = char_ngrams(query)

        if not query_counts:
            return scores

        query_weights = {
            gram: float(count)
            for gram, count in query_counts.items()
        }

        query_norm = math.sqrt(
            sum(value ** 2 for value in query_weights.values())
        ) or 1.0

        for index, (doc_weights, doc_norm) in enumerate(
            self.doc_vectors
        ):
            dot_product = sum(
                value * doc_weights.get(gram, 0.0)
                for gram, value in query_weights.items()
            )

            scores[index] = dot_product / (
                query_norm * doc_norm
            )

        return scores

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
    ) -> list[tuple[dict[str, Any], float]]:
        """Retrieve and rank relevant chunks using RRF."""

        query = query.strip()

        if not query:
            raise ValueError("Query cannot be empty")

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if not self.indexed or not self.chunks:
            return []

        query_tokens = tokenize(query)

        if not query_tokens:
            return []

        bm25_scores = np.asarray(
            self.bm25.get_scores(query_tokens),
            dtype=float,
        )

        character_scores = self._character_scores(query)

        fused_scores = {}

        # Include only documents with positive BM25 scores.
        bm25_matches = np.flatnonzero(bm25_scores > 0)

        bm25_order = bm25_matches[
            np.argsort(-bm25_scores[bm25_matches])
        ]

        # Include only documents with positive character similarity.
        character_matches = np.flatnonzero(character_scores > 0)

        character_order = character_matches[
            np.argsort(-character_scores[character_matches])
        ]

        for rank, index in enumerate(bm25_order):
            fused_scores[int(index)] = (
                fused_scores.get(int(index), 0.0)
                + 1.0 / (self.rrf_k + rank + 1)
            )

        for rank, index in enumerate(character_order):
            fused_scores[int(index)] = (
                fused_scores.get(int(index), 0.0)
                + 1.0 / (self.rrf_k + rank + 1)
            )

        ranked = sorted(
            fused_scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )

        return [
            (self.chunks[index], round(score, 6))
            for index, score in ranked[:top_k]
        ]
