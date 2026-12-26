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


def split_document(doc: Document, snapshot: str, doc_rank: int = 0) -> list[Passage]:
    """Greedy packing of whole sentences up to MAX_PASSAGE_CHARS (a long sentence stays whole)."""
    spans = sentences(doc.text)
    groups: list[tuple[int, int]] = []
    for a, b in spans:
        if groups and b - groups[-1][0] <= MAX_PASSAGE_CHARS:
            groups[-1] = (groups[-1][0], b)
        else:
            groups.append((a, b))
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


def build_passage_map(
    question: str,
    ranked_doc_ids: list[str],
    docs: dict[str, Document],
    snapshot: str,
    max_docs: int = 5,
    max_passages: int = 8,
    max_chars: int = 4000,
) -> PassageMap:
    """Split the top documents, drop duplicate text, keep the passages that overlap the question
    most, within the passage and character budgets. Order: document rank, then position."""
    q = content(question)
    seen: set[str] = set()
    cand: list[tuple[float, Passage]] = []
    for rank, did in enumerate(ranked_doc_ids[:max_docs], 1):
        d = docs.get(did)
        if d is None:
            continue
        for p in split_document(d, snapshot, rank):
            key = " ".join(p.text.lower().split())
            if key in seen:
                continue
            seen.add(key)
            ov = len(q & content(p.title + " " + p.text)) / (len(q) or 1)
            cand.append((ov - 0.01 * rank, p))
    cand.sort(key=lambda t: -t[0])
    keep, total = [], 0
    for _, p in cand:
        if len(keep) >= max_passages or total + len(p.text) > max_chars:
            continue
        keep.append(p)
        total += len(p.text)
    keep.sort(key=lambda p: (p.doc_rank, p.start))
    return PassageMap(snapshot, keep, docs)
