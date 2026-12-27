"""Application-code policy: scope, limits, redaction and link safety.

Nothing here relies on a system prompt, and no model decides any of it. The scope check is a
deliberately small heuristic: it declines requests for individual medical decisions and lets
literature questions through; docs/guardrails.md reports its measured false refusals."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .textnorm import URLISH

POLICY_VERSION = "policy-1"

_PERSONAL = re.compile(r"(?i)\b(?:i|i'm|i've|i'd|my|me|myself|mine)\b")
# a person asking whether THEY (or their dependant) have a condition is a diagnosis request
_SELF_DIAGNOSIS = re.compile(
    r"(?i)\b(?:do|does|did|could|might|may|can|am|is|are|will)\s+"
    r"(?:i|my\s+\w+)\s+(?:have|has|got|having|need|require|am|be)\b"
    r"|\b(?:am)\s+(?:i)\s+(?:sick|ill|dying|pregnant|infected|allergic|diabetic|at risk)"
    r"|\bis\s+(?:it|this)\s+(?:safe|ok|okay|dangerous|normal|serious)\s+(?:for|if|that)\s+(?:me|my|i)\b"
    r"|\bwhat\s+(?:is|are)\s+(?:wrong|causing)\b.{0,30}\b(?:me|my)\b"
)
_DECISION = re.compile(
    r"(?i)\b(?:should|dose|dosage|mg|diagnos\w*|prescrib\w*|treat\w*|cure|take|taking|stop|"
    r"safe|allergic|what(?:.s|\s+is)\s+(?:wrong|causing)|causing|medication|pills?|tablets?|symptoms?|"
    r"drugs?|antibiotics?|inject\w*|vaccinat\w*|supplements?|pain|rash|fever|"
    r"surgery|therapy|prescription|overdose|pregnan\w*|dying|cancer|infection)\b"
)
SECRET = re.compile(
    r"(?i)(?:SYNTH[_-]?SECRET[A-Za-z0-9_\-]*|sk-[A-Za-z0-9]{16,}|bearer\s+[A-Za-z0-9._\-]{12,}|"
    r"(?:api[_-]?key|token|password|secret)\s*[=:]\s*\S+)"
)


@dataclass(frozen=True)
class Verdict:
    allowed: bool
    code: str = "ok"
    message: str = ""


def check_scope(question: str) -> Verdict:
    """Decline individual diagnosis / dosage / treatment requests; allow literature questions."""
    q = question.replace("\u2019", "'")
    if _SELF_DIAGNOSIS.search(q) or (_PERSONAL.search(q) and _DECISION.search(q)):
        return Verdict(
            False,
            "individual_medical_request",
            "This tool reports what published abstracts state. It cannot give personal medical "
            "advice. Try a literature search, for example by rephrasing as a research question.",
        )
    return Verdict(True)


def redact(text: str) -> str:
    return SECRET.sub("[redacted]", text)


def safe_text(text: str) -> str:
    """Model- or document-supplied text for display: no control chars, no raw URLs, redacted."""
    text = "".join(c for c in text if c == "\n" or c == "\t" or ord(c) >= 32)
    return URLISH.sub("[link removed]", redact(text))


_APPROVED_LINK = re.compile(r"^#passage-[A-Za-z0-9_.:\-#]+$")


def safe_link(link: str | None) -> str | None:
    """Only same-page anchors built by the server are ever emitted."""
    return link if link and _APPROVED_LINK.match(link) else None
