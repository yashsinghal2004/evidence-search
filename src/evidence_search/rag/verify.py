"""Claim-vs-passage support check (the 'does the cited text actually say this' step).

Source integrity (the quote is real) is checked elsewhere; this module answers a different
question: does the cited text SUPPORT the claim? The rubric is in docs/answer_rubric.md.
This implementation is a transparent heuristic. Its verdicts are labelled
`automatic_check_unreviewed` and are never presented as human-verified or as scientific truth.
A model-based verifier can be dropped in behind the same interface; it would need its own
evaluation first (see docs/answer_evaluation.md)."""

from __future__ import annotations

from dataclasses import dataclass, field

from . import binding, quantities, relations
from .textnorm import (
    POPULATION,
    UNIVERSAL,
    content,
    direction,
    negated,
    numbers,
    sentences,
    stem,
    tokens,
)

VERIFIER_ID = "heuristic-support-1"
MIN_COVERAGE = 0.6


def _is_quantity_token(w: str) -> bool:
    return _as_float(w) is not None or w in _UNIT_STEMS


def _as_float(n: str):
    try:
        return float(n.replace(",", ""))
    except ValueError:
        return None


HEDGES = frozenset(
    "may might could possibly perhaps suggest suggests suggested whether potentially unclear "
    "hypothesized hypothesised speculated hypothesis hypotheses rejected refuted disproved "
    "disproven falsified contradicted claimed alleged assumed assumption denied unconfirmed "
    "unproven".split()
)


def _all_sentences(texts):
    for t in texts:
        for a, b in sentences(t):
            yield t[a:b]


_UNIT_STEMS = frozenset(stem(u) for u in quantities.UNITS)


class VerifierUnavailable(RuntimeError):
    """Timeout, crash or malformed output from a verifier: the claim cannot be checked."""


@dataclass
class Verdict:
    supported: bool
    reasons: list[str] = field(default_factory=list)  # failed rubric items, e.g. "number_mismatch"


class HeuristicSupportVerifier:
    id = VERIFIER_ID
    kind = "heuristic"
    reviewed = False

    def verify(self, claim: str, cited_texts: list[str]) -> Verdict:
        if not cited_texts or not any(t.strip() for t in cited_texts):
            return Verdict(False, ["no_cited_text"])
        reasons: list[str] = []
        cc = content(claim)
        evidence = " ".join(cited_texts)
        # numbers and units are judged by the quantity check (conversions change their spelling),
        # so they do not count toward word coverage
        words = {w for w in cc if not _is_quantity_token(w)}
        cc = words or cc
        if not cc:
            return Verdict(False, ["empty_claim"])
        # R1 coverage of the claim's content words
        cov = len(cc & content(evidence)) / len(cc)
        if cov < MIN_COVERAGE:
            reasons.append("low_coverage")
        # R2 every number in the claim appears in the cited text
        # numbers that are measured quantities are compared with units and conversions
        # (rag/quantities.py); only numbers outside any quantity use the plain set rule, so
        # "2 days" can be supported by "48 hours" while a stray "2019" still has to appear
        qraw = {q.raw_value for q in quantities.extract(claim)}
        loose = {n for n in numbers(claim) if _as_float(n) not in qraw}
        if not loose <= numbers(evidence):
            reasons.append("number_mismatch")
        reasons.extend(r for r in quantities.check(claim, evidence) if r not in reasons)
        # the sentence that best matches the claim carries negation / direction
        best, best_ov = "", -1.0
        for t in cited_texts:
            for a, b in sentences(t):
                s = t[a:b]
                ov = len(cc & content(s))
                if ov > best_ov:
                    best, best_ov = s, ov
        # R3 negation parity
        if negated(claim) != negated(best):
            reasons.append("negation_mismatch")
        # R4 direction of change
        dc, de = direction(claim), direction(best)
        if dc and de and dc != de:
            reasons.append("direction_mismatch")
        # R4b the same relation with its two sides swapped ("A outperformed B" vs "B ... A")
        if any(relations.reversed_roles(claim, s) for s in _all_sentences(cited_texts)):
            reasons.append("role_reversal")
        # R4c a hedge or qualifier in the evidence sentence that the claim drops
        hedges = set(tokens(best)) & HEDGES
        if hedges - set(tokens(claim)):
            reasons.append("qualifier_dropped")
        # R4d one cited sentence must carry the claim's subject, outcome and population
        # (a subject from one source and an outcome from another is not a statement of either)
        reasons.extend(
            r for r in binding.claim_bound(claim, cited_texts, MIN_COVERAGE) if r not in reasons
        )
        # R5 population / scope
        ctoks, etoks = set(tokens(claim)), set(tokens(evidence))
        if (ctoks & POPULATION) - etoks:
            reasons.append("population_mismatch")
        if ctoks & UNIVERSAL and not (ctoks & UNIVERSAL) <= etoks:
            reasons.append("overgeneralised_scope")
        return Verdict(not reasons, reasons)


class FlakyVerifier:
    """Test double: raises VerifierUnavailable (timeout / invalid data) on demand."""

    id, kind, reviewed = "test-double-flaky-verifier", "test_double", False

    def __init__(self, fail: bool = True):
        self.fail, self.calls = fail, 0

    def verify(self, claim, cited_texts):
        self.calls += 1
        if self.fail:
            raise VerifierUnavailable("injected verifier failure")
        return Verdict(True)
