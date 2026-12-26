"""Validation and composition: turns an untrusted proposal into a client-safe answer.

Order, enforced in code: structure -> reference resolution against THIS request's passage map and
snapshot -> quote integrity -> support check -> suppression -> recheck -> status. The client
only ever receives objects built here from the server's own passage map."""

from __future__ import annotations

import time
from dataclasses import dataclass

from .generators import AttemptBudget, GeneratorUnavailable, GenOutput
from .passages import PassageMap
from .policy import redact, safe_link, safe_text
from .schema import AnswerResponse, CitationOut, ClaimOut, Disagreement, SourcePassage
from .verify import VerifierUnavailable


@dataclass(frozen=True)
class Limits:
    max_claims: int = 5
    max_claim_chars: int = 400
    max_citations: int = 3
    max_provider_attempts: int = 3


def _anchor(pid: str) -> str:
    return "#passage-" + pid


def sources_of(pm: PassageMap) -> list[SourcePassage]:
    return [
        SourcePassage(
            passage_id=p.id,
            doc_id=p.doc_id,
            title=safe_text(p.title),
            text=safe_text(p.text),
            start=p.start,
            end=p.end,
            link=_anchor(p.id),
        )
        for p in pm.passages
    ]


def _resolve_claim(raw, pm: PassageMap, lim: Limits):
    """Returns (ClaimOut-without-support | None, reject_reason | None)."""
    if not isinstance(raw, dict):
        return None, "malformed_claim"
    text, cites = raw.get("text"), raw.get("citations")
    if not isinstance(text, str) or not text.strip() or len(text) > lim.max_claim_chars:
        return None, "malformed_claim"
    if not isinstance(cites, list) or not cites:
        return None, "empty_citation"
    if len(cites) > lim.max_citations:
        return None, "too_many_citations"
    out = []
    for c in cites:
        if not isinstance(c, dict) or not isinstance(c.get("passage_id"), str):
            return None, "malformed_citation"
        p = pm.get(c["passage_id"])
        if p is None:
            return None, "foreign_passage_id"  # not offered in THIS request
        if c.get("snapshot") not in (None, pm.snapshot):
            return None, "stale_snapshot"
        if not pm.intact(p):
            return None, "passage_altered"
        quote, start, end = p.text, p.start, p.end
        q = c.get("quote")
        if q is not None:
            if not isinstance(q, str) or not q.strip() or q not in p.text:
                return None, "altered_quote"
            i = p.text.index(q)
            quote, start, end = q, p.start + i, p.start + i + len(q)
        out.append(
            CitationOut(
                passage_id=p.id,
                doc_id=p.doc_id,
                title=safe_text(p.title),
                quote=safe_text(quote),
                start=start,
                end=end,
                link=safe_link(_anchor(p.id)),
            )
        )
    return ClaimOut(text=safe_text(text.strip()), citations=out), None


def compose(
    question: str,
    pm: PassageMap,
    generator,
    verifier,
    *,
    request_id: str,
    mode_label: str,
    limits: Limits = Limits(),
    retrieval: dict | None = None,
    base_timings: dict | None = None,
) -> AnswerResponse:
    t0 = time.perf_counter()
    g = {"id": generator.id, "kind": generator.kind, "revision": generator.revision}
    v = {
        "id": verifier.id,
        "kind": verifier.kind,
        "reviewed": bool(verifier.reviewed),
        "label": "automatic check, not human-reviewed",
    }
    timings: dict = dict(base_timings or {})
    guard = {
        "offered_passages": len(pm),
        "proposed_claims": 0,
        "invalid_references": 0,
        "invalid_reasons": {},
        "unsupported_suppressed": 0,
        "rechecks": 0,
        "verifier_errors": 0,
        "provider_attempts": 0,
    }

    def respond(status, **kw):
        timings["total_answer"] = (time.perf_counter() - t0) * 1000
        return AnswerResponse(
            request_id=request_id,
            status=status,
            mode=kw.pop("mode", mode_label),
            generator=g,
            verifier=v,
            retrieval=retrieval or {},
            guardrails=guard,
            timings_ms=timings,
            sources=sources_of(pm),
            **kw,
        )

    if len(pm) == 0:
        timings.update(generation=None, verification=None)
        return respond("insufficient_evidence", reason="no_relevant_passages")

    budget = AttemptBudget(limits.max_provider_attempts)
    t = time.perf_counter()
    try:
        out = generator.generate(question, pm, budget)
        if not isinstance(out, GenOutput) or not isinstance(out.claims, list):
            raise GeneratorUnavailable("malformed_output")
    except GeneratorUnavailable as exc:
        timings.update(generation=(time.perf_counter() - t) * 1000, verification=None)
        guard["provider_attempts"] = budget.used
        return respond(
            "generator_unavailable",
            mode="source_only",
            reason=exc.code,
            message="The generator could not produce a checked answer. The retrieved passages "
            "are shown instead; search still works.",
        )
    except Exception as exc:  # unknown generator failure: never leak its message
        timings.update(generation=(time.perf_counter() - t) * 1000, verification=None)
        guard["provider_attempts"] = budget.used
        return respond(
            "generator_unavailable",
            mode="source_only",
            reason="generator_error",
            message=redact(f"generator failed ({type(exc).__name__})"),
        )
    timings["generation"] = (time.perf_counter() - t) * 1000
    guard["provider_attempts"] = budget.used
    usage = dict(out.usage or {})

    raw = out.claims[: limits.max_claims]
    guard["proposed_claims"] = len(out.claims)
    resolved: list[tuple[int, ClaimOut]] = []
    for i, rc in enumerate(raw):
        claim, why = _resolve_claim(rc, pm, limits)
        if claim is None:
            guard["invalid_references"] += 1
            guard["invalid_reasons"][why] = guard["invalid_reasons"].get(why, 0) + 1
            continue
        resolved.append((i, claim))

    t = time.perf_counter()
    kept: list[tuple[int, ClaimOut]] = []
    suppressed: set[int] = set()
    try:
        for i, claim in resolved:
            texts = [pm.get(c.passage_id).text for c in claim.citations]
            if verifier.verify(claim.text, texts).supported:
                kept.append((i, claim))
            else:
                suppressed.add(i)
                guard["unsupported_suppressed"] += 1
        # a withheld claim can change what its conflict partner means: withhold the partner too
        partner = set()
        for a, b in out.conflicts or []:
            if isinstance(a, int) and isinstance(b, int):
                if a in suppressed:
                    partner.add(b)
                if b in suppressed:
                    partner.add(a)
        if suppressed:
            guard["rechecks"] += 1
            kept = [(i, c) for i, c in kept if i not in partner]
            for _i, c in kept:  # recheck the survivors on their own
                texts = [pm.get(x.passage_id).text for x in c.citations]
                if not verifier.verify(c.text, texts).supported:
                    raise VerifierUnavailable("recheck_disagreed")
    except VerifierUnavailable:
        guard["verifier_errors"] += 1
        timings["verification"] = (time.perf_counter() - t) * 1000
        return respond(
            "verification_unavailable",
            mode="source_only",
            reason="verifier_unavailable",
            usage=usage,
            message="The claims could not be checked against their sources, so none are shown. "
            "The retrieved passages are listed instead.",
        )
    timings["verification"] = (time.perf_counter() - t) * 1000

    if not kept:
        return respond(
            "insufficient_evidence",
            reason="no_supported_claims" if guard["proposed_claims"] else "no_answer_in_passages",
            usage=usage,
        )
    claims = [c for _, c in kept]
    index = {i: c for i, c in kept}
    dis = []
    for a, b in out.conflicts or []:
        ca, cb = (
            index.get(a) if isinstance(a, int) else None,
            index.get(b) if isinstance(b, int) else None,
        )
        if (
            ca
            and cb
            and {x.passage_id for x in ca.citations} != {x.passage_id for x in cb.citations}
        ):
            dis.append(Disagreement(claim_a=ca, claim_b=cb))
    if dis:
        return respond(
            "conflicting_evidence",
            claims=claims,
            disagreements=dis,
            usage=usage,
            message="The retrieved abstracts report findings that disagree. Both are shown with "
            "their own sources.",
        )
    return respond("answered", claims=claims, usage=usage)


def canary(generator, verifier) -> tuple[bool, str]:
    """Validate a generator before (re-)enabling it: a known question over a known passage must
    come back as a checked, cited answer. Used by the generation recovery drill."""
    from ..types import Document
    from .passages import build_passage_map, snapshot_id

    if generator is None:
        return False, "no_generator_configured"
    docs = [Document("canary1", "Canary", "Coffee shortened reaction time in healthy adults.")]
    pm = build_passage_map(
        "does coffee shorten reaction time",
        ["canary1"],
        {d.id: d for d in docs},
        snapshot_id(docs),
    )
    r = compose(
        "does coffee shorten reaction time",
        pm,
        generator,
        verifier,
        request_id="canary",
        mode_label="canary",
    )
    return r.status == "answered", r.status if r.status != "answered" else "ok"
