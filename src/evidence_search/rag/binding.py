"""Does ONE cited sentence say what the claim says, about the same subject, outcome and population?

Word coverage over the union of the cited texts cannot see these failures (found in the PR #6
audit): "Sleep improved memory" does not support "Training improved memory"; "Training improved
balance in children and memory in adults" does not support "... memory in children"; and a
subject from one source plus an outcome from another is not a statement of any source.

The rule is deliberately conservative: it asks for a single sentence that contains the claim's
subject and outcome terms, whose matching verb is governed by the claim's subject, and whose nearest
population word to the outcome is one the claim names. When the claim has no recognisable
subject-verb-outcome shape it falls back to requiring one sentence with enough coverage, never the
union. It is a heuristic. A paraphrase it cannot match is abstained on (a false abstention, tracked
in docs/pr6_audit_response.md), not accepted. Verbatim statements always pass."""

from __future__ import annotations

from dataclasses import dataclass

from . import quantities
from .relations import _BOUNDARY, _is_relation
from .textnorm import DOWN, NEG_CUES, POPULATION, STOP, UP, content, sentences, stem, tokens

_CLAUSE_BREAK = frozenset("and but while whereas although because".split()) | _BOUNDARY
_POP_STEMS = frozenset(stem(p) for p in POPULATION)
# causal verbs without a tell-tale suffix; "make" and "cause" are one relation for support purposes
_CAUSAL = frozenset(
    "make makes made cause causes caused lead leads led result results resulted produce "
    "produces produced trigger triggers triggered induce induces induced".split()
)
_CAUSAL_STEM = "caus"


def _canon(w: str) -> str:
    return _CAUSAL_STEM if w in _CAUSAL else stem(w)


_UNIT_STEMS = frozenset(stem(u) for u in quantities.UNITS)


def _is_quantity(w: str) -> bool:
    return w.replace(",", "").replace(".", "").isdigit() or stem(w) in _UNIT_STEMS


@dataclass(frozen=True)
class Parts:
    subject: frozenset[str]
    verb: str  # stem
    outcome: frozenset[str]
    populations: frozenset[str]  # stems of population words the claim names


def _verb_index(words: list[str]) -> int | None:
    """First direction verb, else first past-tense verb, else first relation-like word, looked
    for in the main clause only (before the first preposition or time word)."""
    cut = next((i for i, w in enumerate(words) if i > 0 and w in _BOUNDARY), len(words))
    words = words[:cut]
    for pred in (
        lambda w: w in UP or w in DOWN or w in _CAUSAL,
        lambda w: w.endswith("ed") and len(w) > 4 and w not in STOP,
        _is_relation,
    ):
        for i, w in enumerate(words):
            if pred(w) and stem(w) not in _POP_STEMS:
                return i
    return None


def _terms(words) -> frozenset[str]:
    return frozenset(
        stem(w)
        for w in words
        if w not in STOP
        and w not in NEG_CUES
        and len(w) > 1
        and not _is_quantity(w)
        and stem(w) not in _POP_STEMS
    )


def parts(text: str) -> Parts | None:
    words = tokens(text)
    vi = _verb_index(words)
    if vi is None:
        return None
    subject, outcome = _terms(words[:vi]), _terms(words[vi + 1 :])
    if not subject or not outcome:
        return None
    pops = frozenset(stem(w) for w in words if stem(w) in _POP_STEMS)
    return Parts(subject, _canon(words[vi]), outcome, pops)


def _governing_verb(ew: list[str], verb: str, outcome: frozenset[str]) -> int | None:
    cands = [i for i, w in enumerate(ew) if _canon(w) == verb]
    if not cands:
        return None
    first_out = next((i for i, w in enumerate(ew) if stem(w) in outcome), None)
    if first_out is None:
        return cands[-1]
    before = [i for i in cands if i < first_out]
    return before[-1] if before else cands[0]


def _subject_window(ew: list[str], j: int) -> list[str]:
    if j + 1 < len(ew) and ew[j + 1] == "by":  # passive: "memory was improved by training"
        rest = ew[j + 2 : j + 6]
        for k, w in enumerate(rest):
            if w in _CLAUSE_BREAK:
                rest = rest[:k]
                break
        return rest
    k = j
    while k > 0 and ew[k - 1] not in _CLAUSE_BREAK:
        k -= 1
    return ew[k:j]


def _attached_population(ew: list[str], outcome: frozenset[str]) -> str | None:
    """The population word nearest the outcome term (ties go to the one that follows it)."""
    pos = [i for i, w in enumerate(ew) if stem(w) in outcome]
    pops = [(i, stem(w)) for i, w in enumerate(ew) if stem(w) in _POP_STEMS]
    if not pos or not pops:
        return None
    anchor = pos[0]
    best = min(pops, key=lambda p: (abs(p[0] - anchor), 0 if p[0] > anchor else 1))
    return best[1]


def sentence_binds(p: Parts, sentence: str) -> list[str]:
    """Reasons the sentence does not state the claim's relation; [] when it does."""
    ew = tokens(sentence)
    present = {stem(w) for w in ew}
    if not (p.subject | p.outcome) <= present:
        return ["unbound_terms"]
    j = _governing_verb(ew, p.verb, p.outcome)
    if j is not None:
        window = _terms(_subject_window(ew, j))
        if not p.subject <= window:
            return ["subject_not_bound"]
    if p.populations:
        att = _attached_population(ew, p.outcome)
        if att is not None and att not in p.populations:
            return ["population_not_bound"]
    return []


def claim_bound(claim: str, cited_texts: list[str], min_coverage: float) -> list[str]:
    """[] when some single cited sentence supports the claim's structure, else the reasons from
    the closest sentence (never a union across sentences or sources)."""
    norm = " ".join(tokens(claim))
    if norm and any(norm in " ".join(tokens(t)) for t in cited_texts):
        return []  # a verbatim statement of the source is supported by construction
    p = parts(claim)
    cc = {w for w in content(claim) if not _is_quantity(w)}
    best_reasons: list[str] | None = None
    for t in cited_texts:
        for a, b in sentences(t):
            s = t[a:b]
            if p is None:
                if cc and len(cc & content(s)) / len(cc) >= min_coverage:
                    return []
                reasons = ["unbound_claim"]
            else:
                reasons = sentence_binds(p, s)
                if not reasons:
                    return []
            if best_reasons is None or len(reasons) < len(best_reasons):
                best_reasons = reasons
    return best_reasons or ["unbound_claim"]
