"""Claim-vs-passage support check (the 'does the cited text actually say this' step).

Source integrity (the quote is real) is checked elsewhere; this module answers a different
question: does the cited text SUPPORT the claim? The rubric is in docs/answer_rubric.md.
This implementation is a transparent heuristic. Its verdicts are labelled
`automatic_check_unreviewed` and are never presented as human-verified or as scientific truth.
A model-based verifier can be dropped in behind the same interface; it would need its own
evaluation first (see docs/answer_evaluation.md)."""

from __future__ import annotations

from dataclasses import dataclass, field

from . import quantities
from .textnorm import (
    POPULATION,
    UNIVERSAL,
    content,
    direction,
    negated,
    numbers,
    sentences,
    tokens,
)

VERIFIER_ID = "heuristic-support-1"
MIN_COVERAGE = 0.6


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
        if not cc:
            return Verdict(False, ["empty_claim"])
        # R1 coverage of the claim's content words
        cov = len(cc & content(evidence)) / len(cc)
        if cov < MIN_COVERAGE:
            reasons.append("low_coverage")
        # R2 every number in the claim appears in the cited text
        if not numbers(claim) <= numbers(evidence):
            reasons.append("number_mismatch")
        else:  # value, unit, and what it measures must agree too (rag/quantities.py)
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
