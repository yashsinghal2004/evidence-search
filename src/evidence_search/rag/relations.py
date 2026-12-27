"""Who did what to whom: detect a claim that reverses a directional relation in its evidence.

"Team Alpha outperformed Team Beta" and "Team Beta outperformed Team Alpha" share every content
word, so word overlap cannot tell them apart. This module compares the ORDER of the two sides
around a shared relation word (usually a past-tense verb or a comparative such as "higher than").

It is a heuristic with stated limits: it needs one relation word that appears once in both texts
and distinct entity words on each side. When the roles cannot be resolved (the same words appear on
both sides, several relation words disagree) it does not guess; the claim then relies on the other
checks, and docs/guardrails.md lists this as a remaining risk."""

from __future__ import annotations

from .textnorm import STOP, stem, tokens

_PASSIVE_MARK = "by"
_COMPARATIVE = frozenset("than".split())
# a side of the relation ends at a preposition or time word: "memory improved AFTER training"
# does not make "training" the object of "improved"
_BOUNDARY = frozenset(
    "after before during in on at with within over among following without between via "
    "under since while when whereas although because".split()
)


def _is_relation(tok: str) -> bool:
    return len(tok) > 4 and (tok.endswith("ed") or tok.endswith("s")) and tok not in STOP


def _sides(words: list[str], i: int, span: int = 4) -> tuple[set[str], set[str]]:
    left_words = words[max(0, i - span) : i]
    for k in range(len(left_words) - 1, -1, -1):  # keep only the words after the last boundary
        if left_words[k] in _BOUNDARY:
            left_words = left_words[k + 1 :]
            break
    left = {stem(w) for w in left_words if w not in STOP}
    right_words = words[i + 1 : i + 1 + span]
    passive = bool(right_words) and right_words[0] == _PASSIVE_MARK
    if passive:
        right_words = right_words[1:]
    for k, w in enumerate(right_words):  # keep only the words before the first boundary
        if w in _BOUNDARY:
            right_words = right_words[:k]
            break
    right = {stem(w) for w in right_words if w not in STOP}
    return (right, left) if passive else (left, right)  # (agent side, patient side)


def reversed_roles(claim: str, evidence: str) -> bool:
    """True when claim and evidence use the same relation word with the two sides swapped."""
    cw, ew = tokens(claim), tokens(evidence)
    for i, w in enumerate(cw):
        if not _is_relation(w) and w not in _COMPARATIVE:
            continue
        if cw.count(w) != 1 or ew.count(w) != 1:
            continue
        j = ew.index(w)
        ca, cp = _sides(cw, i)
        ea, ep = _sides(ew, j)
        ca, cp = ca - cp, cp - ca  # words unique to each side (drops shared words like "team")
        ea, ep = ea - ep, ep - ea
        if ca and cp and ea and ep and not (ca & ea) and (ca & ep) and (cp & ea):
            return True
    return False
