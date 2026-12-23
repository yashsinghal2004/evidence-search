"""BM25 retriever (bm25s, Lucene variant, k1=1.2, b=0.75) over title + abstract."""

from __future__ import annotations

import bm25s
import numpy as np

from .tokenize import tokenize
from .types import Document

K1 = 1.2
B = 0.75


class BM25Index:
    def __init__(self, docs: list[Document], k1: float = K1, b: float = B):
        self.docs = docs
        self.k1, self.b = k1, b
        self.ids = [d.id for d in docs]
        tokens = [tokenize(d.full_text) for d in docs]
        self._retriever = bm25s.BM25(k1=k1, b=b, method="lucene")
        self._retriever.index(tokens, show_progress=False)

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        """Top-k (doc_id, score). Only documents with at least one matching term are returned.
        Ties are broken by ascending document ID so output is deterministic."""
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        scores = np.asarray(self._retriever.get_scores(q_tokens), dtype=np.float64)
        hit = np.flatnonzero(scores > 0.0)
        ranked = sorted(
            ((self.ids[i], float(scores[i])) for i in hit), key=lambda t: (-round(t[1], 10), t[0])
        )
        return ranked[:k]
