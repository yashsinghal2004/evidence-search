"""Relevance signals for passage selection that come from retrieval models, not word overlap.

`build_passage_map(..., relevance=cross_encoder_relevance(ce))` scores each candidate passage with
the same cross-encoder the search path already uses (rerank.CrossEncoder), so the evidence offered
to the generator is chosen by a trained relevance model. The scores only ORDER passages. Every
passage is still an exact span of the stored text and still has to pass the engine's citation and
support checks, so a better selector cannot make an unsupported claim visible.
"""

from __future__ import annotations

from ..types import Document


def cross_encoder_relevance(cross_encoder):
    """Adapter: CrossEncoder.score(query, [Document]) -> callable(question, passages) -> scores."""

    def score(question: str, passages) -> list[float]:
        docs = [Document(p.id, p.title, p.text) for p in passages]
        return [float(x) for x in cross_encoder.score(question, docs)]

    return score
