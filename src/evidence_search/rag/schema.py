"""Typed answer contract. Everything the client sees is built from these validated objects."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints

NOTICE = (
    "Reports what the retrieved abstracts state. It does not establish that a finding is true, "
    "and it is not medical advice."
)
STATUSES = (
    "answered",
    "insufficient_evidence",
    "conflicting_evidence",
    "declined_out_of_scope",
    "generator_unavailable",
    "verification_unavailable",
    "blocked",
)


class CitationOut(BaseModel):
    passage_id: str
    doc_id: str
    title: str
    quote: str  # exact text of the stored passage (or the exact quoted span inside it)
    start: int
    end: int
    link: str | None = None  # same-page anchor only


class ClaimOut(BaseModel):
    text: str
    citations: list[CitationOut]
    support: str = "automatic_check_unreviewed"


class SourcePassage(BaseModel):
    passage_id: str
    doc_id: str
    title: str
    text: str
    start: int
    end: int
    link: str


class Disagreement(BaseModel):
    claim_a: ClaimOut
    claim_b: ClaimOut


class AnswerResponse(BaseModel):
    request_id: str
    status: str
    mode: str  # extractive | generated | extractive_fallback | test_double | source_only | none
    reason: str | None = None  # machine-readable code for non-answered outcomes
    message: str | None = None
    claims: list[ClaimOut] = Field(default_factory=list)
    disagreements: list[Disagreement] = Field(default_factory=list)
    sources: list[SourcePassage] = Field(default_factory=list)  # all passages offered
    generator: dict = Field(default_factory=dict)  # id / kind / revision (no secrets)
    verifier: dict = Field(default_factory=dict)  # id / kind / reviewed
    retrieval: dict = Field(default_factory=dict)  # variant, fallback, data + index version
    guardrails: dict = Field(default_factory=dict)  # counts only, never claim text
    usage: dict = Field(default_factory=dict)
    timings_ms: dict[str, float | None] = Field(default_factory=dict)  # None = stage skipped
    notice: str = NOTICE


class AnswerRequest(BaseModel):
    question: str = Field(max_length=500)
    # earlier questions of the same conversation, oldest first; used only to resolve a follow-up
    # ("what about older adults?") into a standalone retrieval query. Optional and additive.
    history: list[Annotated[str, StringConstraints(max_length=500)]] = Field(
        default_factory=list, max_length=4
    )
    mode: str = Field(default="extractive", pattern="^(extractive|generated)$")
    allow_extractive_fallback: bool = False
    # when mode=generated and the generator finds no supported claim, show the verified extractive
    # answer instead, labelled mode=extractive_fallback / reason=generator_abstained
    fallback_on_abstain: bool = False
    variant: str | None = Field(default=None, max_length=16, pattern="^[A-Za-z0-9_]+$")
    max_passages: int = Field(default=8, ge=1, le=12)
    client: str = Field(default="api", pattern="^(api|ui|bench|eval)$")
