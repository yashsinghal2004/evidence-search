"""Reciprocal rank fusion. Fuses by document ID using ranks only (raw scores are incomparable)."""

from __future__ import annotations

RRF_K = 60


def rrf(
    rankings: dict[str, list[str]], k: int = RRF_K, top_k: int | None = None
) -> list[tuple[str, float]]:
    """rankings: stage name -> doc ids best-first. score(d) = sum over stages of 1/(k + rank),
    ranks 1-based; a document absent from a stage contributes 0. Ties by ascending doc id."""
    scores: dict[str, float] = {}
    for ids in rankings.values():
        for rank, doc_id in enumerate(ids, 1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    fused = sorted(scores.items(), key=lambda t: (-round(t[1], 12), t[0]))
    return fused[:top_k] if top_k else fused
