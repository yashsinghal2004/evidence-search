"""Tokenizer for BM25.

Rules (kept deliberately simple and explainable):
  * Unicode NFKC, lowercase. No stemming, no accent stripping.
  * A token is a run of letters/digits. Runs joined by '-', '_' or '/' form a compound.
  * A compound ("il-6", "t-cell", "tnf/alpha") is emitted whole AND as its parts, so both the
    exact biomedical term and its pieces can match. Consequence: a compound matched in both
    query and document contributes several matching terms (a mild exact-term boost).
  * Digits are kept ("6", "2019"); single letters/digits are kept unless they are stop words.
  * A small English stop list is dropped. Negations ("no", "not") are kept on purpose.
"""

from __future__ import annotations

import re
import unicodedata

STOP_WORDS = frozenset(
    """a an and are as at be been by did do does for from had has have in into is it its of on
    or s so than that the their then there these they this those to was were what when where
    which who whom will with would""".split()
)

_COMPOUND_RE = re.compile(r"[^\W_]+(?:[-_/][^\W_]+)*")
_SPLIT_RE = re.compile(r"[-_/]")


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).lower()
    out: list[str] = []
    for match in _COMPOUND_RE.finditer(text):
        compound = match.group()
        parts = _SPLIT_RE.split(compound)
        if len(parts) > 1:
            out.append(compound)
        out.extend(p for p in parts if p not in STOP_WORDS)
    return out
