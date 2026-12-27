"""Canonical passages: exact character spans of the stored abstract, never search snippets.

A passage id is `<doc_id>#p<n>`; (doc_id, start, end) are character offsets into `Document.text`
of one corpus snapshot. `Passage.text` is always `doc.text[start:end]`; `PassageMap.resolve`
re-checks that before any quotation is shown, so a reference can never display altered text."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from ..types import Document
from .textnorm import content, sentences

MAX_PASSAGE_CHARS = 600


def snapshot_id(docs) -> str:
    """Content hash of the corpus: changes if any id, title or text changes."""
    h = hashlib.sha256()
    for d in sorted(docs, key=lambda d: d.id):
        h.update(f"{d.id}\x00{d.title}\x00{d.text}\x01".encode())
    return h.hexdigest()[:16]


@dataclass(frozen=True)
class Passage:
    id: str
    doc_id: str
    title: str
    start: int
    end: int
    text: str
    snapshot: str
    doc_rank: int = 0


def split_document(
    doc: Document, snapshot: str, doc_rank: int = 0, overlap: int = 0
) -> list[Passage]:
    """Greedy packing of whole sentences up to MAX_PASSAGE_CHARS (a long sentence stays whole).

    `overlap` > 0 starts every passage after the first `overlap` sentences early, so a statement
    that straddles a boundary (a finding in one sentence, its qualifier in the next) is whole in
    at least one passage. Spans are still exact character offsets of the stored text. Default 0
    reproduces the original split exactly."""
    spans = sentences(doc.text)
    idx: list[list[int]] = []  # [first_sentence, last_sentence] per passage
    for i, (_a, b) in enumerate(spans):
        if idx and b - spans[idx[-1][0]][0] <= MAX_PASSAGE_CHARS:
            idx[-1][1] = i
        else:
            idx.append([i, i])
    groups = [
        (spans[max(0, lo - (overlap if k else 0))][0], spans[hi][1])
        for k, (lo, hi) in enumerate(idx)
    ]
    return [
        Passage(f"{doc.id}#p{i}", doc.id, doc.title, a, b, doc.text[a:b], snapshot, doc_rank)
        for i, (a, b) in enumerate(groups)
    ]


class PassageMap:
    """The passages offered for ONE request against ONE snapshot. Only ids in here can be cited."""

    def __init__(self, snapshot: str, passages: list[Passage], docs: dict[str, Document]):
        self.snapshot = snapshot
        self.passages = passages
        self._by_id = {p.id: p for p in passages}
        self._docs = docs

    def __len__(self) -> int:
        return len(self.passages)

    def get(self, pid: str) -> Passage | None:
        return self._by_id.get(pid)

    def intact(self, p: Passage) -> bool:
        d = self._docs.get(p.doc_id)
        return d is not None and d.text[p.start : p.end] == p.text


def _similarity(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def build_passage_map(
    question: str,
    ranked_doc_ids: list[str],
    docs: dict[str, Document],
    snapshot: str,
    max_docs: int = 5,
    max_passages: int = 8,
    max_chars: int = 4000,
    *,
    relevance=None,
    mmr_lambda: float | None = None,
    overlap: int = 0,
) -> PassageMap:
    """Split the top documents, drop duplicate text, keep the passages that best fit the question
    within the passage and character budgets. Order of the result: document rank, then position.

    Defaults reproduce the original lexical selection. Opt-ins, each measured before use:
      relevance  : callable(question, passages) -> list[float], e.g. a cross-encoder
                   (rag/select.py); replaces lexical overlap as the relevance signal, the
                   document-rank penalty still applies;
      mmr_lambda : maximal marginal relevance in (0, 1]; below 1 a passage that repeats one already
                   chosen is penalised, so the budget buys coverage and not near-duplicates;
      overlap    : sentences shared between consecutive passages (see split_document)."""
    q = content(question)
    seen: set[str] = set()
    cand: list[tuple[float, Passage]] = []
    for rank, did in enumerate(ranked_doc_ids[:max_docs], 1):
        d = docs.get(did)
        if d is None:
            continue
        for p in split_document(d, snapshot, rank, overlap):
            key = " ".join(p.text.lower().split())
            if key in seen:
                continue
            seen.add(key)
            ov = len(q & content(p.title + " " + p.text)) / (len(q) or 1)
            cand.append((ov - 0.01 * rank, p))
    if relevance is not None and cand:
        raw = [float(x) for x in relevance(question, [p for _, p in cand])]
        lo, hi = min(raw), max(raw)
        span = (hi - lo) or 1.0  # min-max: a cross-encoder logit is not a probability
        cand = [
            ((r - lo) / span - 0.01 * p.doc_rank, p) for r, (_, p) in zip(raw, cand, strict=True)
        ]
    cand.sort(key=lambda t: -t[0])
    keep, total = [], 0
    if mmr_lambda is not None and 0.0 < mmr_lambda < 1.0:
        toks = {p.id: content(p.title + " " + p.text) for _, p in cand}
        pool = list(cand)
        while pool and len(keep) < max_passages:
            best_i, best = -1, float("-inf")
            for i, (rel, p) in enumerate(pool):
                if total + len(p.text) > max_chars:
                    continue
                red = max((_similarity(toks[p.id], toks[k.id]) for k in keep), default=0.0)
                score = mmr_lambda * rel - (1.0 - mmr_lambda) * red
                if score > best:
                    best_i, best = i, score
            if best_i < 0:
                break
            _, p = pool.pop(best_i)
            keep.append(p)
            total += len(p.text)
    else:
        for _, p in cand:
            if len(keep) >= max_passages or total + len(p.text) > max_chars:
                continue
            keep.append(p)
            total += len(p.text)
    keep.sort(key=lambda p: (p.doc_rank, p.start))
    return PassageMap(snapshot, keep, docs)
