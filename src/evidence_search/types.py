"""Shared result and request types. IDs are always strings."""

from __future__ import annotations

from dataclasses import dataclass, field

MAX_QUERY_CHARS = 500
MIN_TOP_K = 1
MAX_TOP_K = 10


class InvalidRequest(ValueError):
    """Raised for bad user input (blank query, bad top_k, ...)."""


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str

    @property
    def full_text(self) -> str:
        return f"{self.title}. {self.text}" if self.title else self.text


@dataclass
class SearchResult:
    """One ranked document. `scores` are raw per-stage scores, NOT probabilities and not
    comparable across stages. `source_ranks` maps stage name -> 1-based rank in that stage."""

    doc_id: str
    title: str
    snippet: str
    rank: int
    scores: dict[str, float] = field(default_factory=dict)
    source_ranks: dict[str, int] = field(default_factory=dict)


def validate_query(query: str) -> str:
    if not isinstance(query, str) or not query.strip():
        raise InvalidRequest("query must be a non-blank string")
    if len(query) > MAX_QUERY_CHARS:
        raise InvalidRequest(f"query must be at most {MAX_QUERY_CHARS} characters")
    return query.strip()


def validate_top_k(top_k: int) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise InvalidRequest("top_k must be an integer")
    if not MIN_TOP_K <= top_k <= MAX_TOP_K:
        raise InvalidRequest(f"top_k must be between {MIN_TOP_K} and {MAX_TOP_K}")
    return top_k


def make_snippet(text: str, limit: int = 220) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0]
    return cut + "…"
