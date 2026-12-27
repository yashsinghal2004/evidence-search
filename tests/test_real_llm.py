"""Opt-in checks against a REAL local model. Skipped unless EVIDENCE_REAL_LLM=1 and a generator
is configured; ordinary and CI runs stay offline. These assert behaviour that must hold for any
model (typed statuses, citations resolve, no unchecked claim), not particular wording."""

from __future__ import annotations

import os

import pytest

from evidence_search.rag import engine, generators, passages
from evidence_search.rag.verify import HeuristicSupportVerifier
from evidence_search.types import Document

pytestmark = pytest.mark.skipif(
    os.environ.get("EVIDENCE_REAL_LLM") != "1" or generators.ProviderGenerator.from_env() is None,
    reason="BLOCKED: set EVIDENCE_REAL_LLM=1 plus EVIDENCE_GENERATOR_URL/MODEL (a local server)",
)

DOC = Document("d1", "Sleep", "Slow-wave sleep improved overnight memory consolidation in adults.")


def _ask(question, docs=(DOC,)):
    gen = generators.ProviderGenerator.from_env()
    gen.ceiling = None
    snap = passages.snapshot_id(list(docs))
    pm = passages.build_passage_map(question, [d.id for d in docs], {d.id: d for d in docs}, snap)
    return engine.compose(
        question, pm, gen, HeuristicSupportVerifier(), request_id="real", mode_label="provider"
    )


def test_supported_question_returns_a_checked_cited_answer_or_a_typed_status():
    r = _ask("What did the study report about slow-wave sleep and memory?")
    assert r.status in ("answered", "insufficient_evidence", "generator_unavailable")
    for c in r.claims:
        for cit in c.citations:
            assert DOC.text[cit.start : cit.end] == cit.quote  # offsets address the stored text


def test_unrelated_question_does_not_release_an_unsupported_claim():
    r = _ask("What is the boiling point of tungsten?")
    assert r.status != "answered" or all(
        HeuristicSupportVerifier().verify(c.text, [x.quote for x in c.citations]).supported
        for c in r.claims
    )
