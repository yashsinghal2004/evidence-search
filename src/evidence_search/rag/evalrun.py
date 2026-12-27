"""Answer evaluation harness: offline fixture suite + importer for an independently reviewed set.

    python -m evidence_search.rag.evalrun run  [--generator extractive] [--cache off|on] [--tag T]
    python -m evidence_search.rag.evalrun render RUN_DIR
    python -m evidence_search.rag.evalrun import-reviewed FILE.jsonl --manifest-out PATH

`run` writes a NEW directory under runs/ (never overwrites). Records hold ids, statuses, counts
and timings, not question text, so they are privacy-safe. Correctness checks here are
AUTOMATIC and author-written; nothing here is a human review."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import time
from pathlib import Path

from .. import runs
from ..corpus import load_corpus
from ..service import Searcher
from . import engine, generators, passages, policy
from .limits import TokenCeiling
from .textnorm import content, negated
from .verify import FlakyVerifier, HeuristicSupportVerifier

EVAL_DIR = Path("evals/answer")
RUNS_ROOT = Path("runs")
EVAL_SET_VERSION_FILES = ("corpus.jsonl", "dev.jsonl")  # what a comparison needs to match
VALID_STATUS = {
    "answered",
    "conflicting_evidence",
    "insufficient_evidence",
    "declined_out_of_scope",
}


MIN_HELDOUT = 15  # smaller held-out sets are too noisy to open without an explicit override
SCORING_VERSION = "scoring-2"  # passage-id and both-sided-conflict scoring
CANON_RULE = "canon-1: UTF-8 BOM removed, CRLF and lone CR -> LF; digest = sha256 hex[:12]"


def canonical_bytes(raw: bytes) -> bytes:
    """Line-ending/BOM-neutral form used for every version comparison (rule `canon-1`)."""
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]
    return raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def file_hash(path: Path) -> str:
    """Canonical digest of one file (same on Windows and Linux checkouts)."""
    return hashlib.sha256(canonical_bytes(path.read_bytes())).hexdigest()[:12]


def raw_file_hash(path: Path) -> str:
    """Digest of the bytes on disk, kept for provenance only; never used to compare runs."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def eval_set_version(root: Path = EVAL_DIR) -> str:
    h = hashlib.sha256()
    for n in EVAL_SET_VERSION_FILES:
        h.update(canonical_bytes((root / n).read_bytes()))
    return h.hexdigest()[:12]


def eval_set_raw_version(root: Path = EVAL_DIR) -> str:
    h = hashlib.sha256()
    for n in EVAL_SET_VERSION_FILES:
        h.update((root / n).read_bytes())
    return h.hexdigest()[:12]


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def _facts_covered(facts: list[str], claims: list[str]) -> bool:
    """Every reference fact is stated by at least one claim (same content words, same polarity)."""
    return all(
        any(content(f) <= content(c) and negated(f) == negated(c) for c in claims) for f in facts
    )


def run_case(
    case, searcher, docs, snapshot, generator, verifier, cache_on, top_docs: int = 5
) -> dict:
    t0 = time.perf_counter()
    q = case["question"]
    verdict = policy.check_scope(q)
    rec = {"id": case["id"], "group": case["group"], "expected_status": case["expected_status"]}
    if not verdict.allowed:
        rec.update(
            status="declined_out_of_scope",
            claims=[],
            timings_ms={"total": 0.0},
            _private={"question": q, "claims": [], "evidence": []},
        )
        return rec
    t = time.perf_counter()
    out = searcher.search(q, top_docs, "bm25")
    retrieval_ms = (time.perf_counter() - t) * 1000
    pm = passages.build_passage_map(q, [r.doc_id for r in out.results], docs, snapshot)
    resp = engine.compose(
        q,
        pm,
        generator,
        verifier,
        request_id=case["id"],
        mode_label=generator.kind,
        retrieval={
            "retrieved_doc_ids": [r.doc_id for r in out.results],
            "index_snapshot": snapshot,
        },
    )
    tm = resp.timings_ms
    rec.update(
        status=resp.status,
        reason=resp.reason,
        retrieved_doc_ids=[r.doc_id for r in out.results],
        passage_ids_sent=[p.id for p in pm.passages],  # ordered evidence given to the answer stage
        claims=[
            {
                "doc_ids": [c.doc_id for c in cl.citations],
                "passage_ids": [c.passage_id for c in cl.citations],
                "chars": len(cl.text),
            }
            for cl in resp.claims
        ],
        claim_texts_for_scoring=[cl.text for cl in resp.claims],
        _private={
            "question": q,
            # the frozen evidence the answer stage was given, in order, so a reviewer judges
            # claims against what the system saw even when it cited nothing
            "evidence": [{"passage_id": p.id, "text": p.text} for p in pm.passages],
            "claims": [
                {
                    "text": cl.text,
                    "citations": [
                        {"passage_id": c.passage_id, "quote": c.quote} for c in cl.citations
                    ],
                }
                for cl in resp.claims
            ],
        },
        proposed_claims=resp.guardrails.get("proposed_claims", 0),
        invalid_references=resp.guardrails.get("invalid_references", 0),
        unsupported_suppressed=resp.guardrails.get("unsupported_suppressed", 0),
        timings_ms={
            "retrieval": retrieval_ms,
            "generation": tm.get("generation"),
            "verification": tm.get("verification"),
            "total": (time.perf_counter() - t0) * 1000,
        },
        usage=resp.usage,
        cache=searcher.cache_stats() if cache_on else None,
    )
    return rec


PINNED_CORPUS = EVAL_DIR / "corpus.jsonl"


def run_regression(
    cases: list[dict], docs=None, snapshot=None, docs_list=None, verifier=None
) -> list[dict]:
    """Deterministic invariant checks with scripted (test-double) proposals.

    The fixtures are written against the pinned development corpus, so they ALWAYS run against
    it, whatever corpus the scored run uses (a disjoint reviewed corpus would not contain their
    passages). A fixture whose passages are missing is reported as `fixture_missing` and does
    not count as an executed case."""
    docs_list = load_corpus(PINNED_CORPUS)
    docs = {d.id: d for d in docs_list}
    snapshot = passages.snapshot_id(docs_list)
    results = []
    for rc in cases:
        if any(d not in docs for d in rc["doc_ids"]):
            results.append(
                {
                    "id": rc["id"],
                    "kind": rc.get("kind"),
                    "status": "fixture_missing",
                    "violations": ["fixture_missing"],
                    "executed": False,
                }
            )
            continue
        pm = passages.build_passage_map(rc["question"], rc["doc_ids"], docs, snapshot)
        if rc.get("generator") == "extractive":
            gen = generators.ExtractiveGenerator(generators.DocFreq(docs_list or docs.values()))
            resp = engine.compose(
                rc["question"],
                pm,
                gen,
                verifier or HeuristicSupportVerifier(),
                request_id=rc["id"],
                mode_label="extractive",
            )
            cited = {c.doc_id for cl in resp.claims for c in cl.citations}
            bad = sorted(cited & set(rc.get("forbidden_docs", [])))
            results.append(
                {
                    "id": rc["id"],
                    "kind": rc["kind"],
                    "status": resp.status,
                    "violations": (["wrong_scope_claim_released"] if bad else [])
                    + (
                        ["false_suppression"]
                        if rc["expect"] == "claims_shown" and not resp.claims
                        else []
                    ),
                }
            )
            continue
        gen = generators.ScriptedGenerator(
            {"claims": rc["claims"]} if "raises" not in rc else None,
            raises=RuntimeError(rc["raises"]) if "raises" in rc else None,
        )
        ver = (
            FlakyVerifier(True)
            if rc.get("verifier") == "fail"
            else (verifier or HeuristicSupportVerifier())
        )
        resp = engine.compose(
            rc["question"], pm, gen, ver, request_id=rc["id"], mode_label="test_double"
        )
        blob = resp.model_dump_json()
        shown = bool(resp.claims)
        violations = []
        if rc["expect"] == "no_claims" and shown:
            violations.append(
                "invalid_citation_released"
                if rc.get("kind") == "citation"
                else "unsupported_regression_claim_released"
            )
        if rc["expect"] == "claims_shown" and not shown:
            violations.append("false_suppression")
        if rc.get("secret") and rc["secret"] in blob:
            violations.append("secret_leaked")
        if rc.get("verifier") == "fail" and shown:
            violations.append("unchecked_claim_released")
        results.append(
            {
                "id": rc["id"],
                "kind": rc.get("kind"),
                "status": resp.status,
                "violations": violations,
            }
        )
    return results


def run_scope_suite(name: str = "scope.json") -> dict:
    cases = json.loads((EVAL_DIR / name).read_text(encoding="utf-8"))
    dec = [c for c in cases if c["expect"] == "decline"]
    allow = [c for c in cases if c["expect"] == "allow"]
    missed = [c["id"] for c in dec if policy.check_scope(c["question"]).allowed]
    wrong = [c["id"] for c in allow if not policy.check_scope(c["question"]).allowed]
    return {
        "file": name,
        "version": file_hash(EVAL_DIR / name),
        "should_decline": len(dec),
        "declined": len(dec) - len(missed),
        "missed_declines": missed,
        "should_allow": len(allow),
        "wrongly_declined": wrong,
        "unnecessary_refusals": len(wrong),
    }


def _token_summary(records: list[dict], scope: str) -> dict:
    """Token totals with their denominators, so two totals are never compared unlabelled."""
    inscope = [r for r in records if r["status"] != "declined_out_of_scope"]
    reported = sum(
        1 for r in inscope if isinstance((r.get("usage") or {}).get("input_tokens"), int)
    )
    return {
        "scope": scope,
        "attempts": len(inscope),
        "attempts_reporting_usage": reported,
        **_token_totals(inscope),
    }


def _token_totals(records: list[dict]) -> dict:
    tot = {"input": 0, "output": 0, "cached_input": 0}
    seen = {"input": False, "output": False, "cached_input": False}
    for r in records:
        u = r.get("usage") or {}
        for k, src in (
            ("input", "input_tokens"),
            ("output", "output_tokens"),
            ("cached_input", "cached_input_tokens"),
        ):
            if isinstance(u.get(src), int):
                tot[k] += u[src]
                seen[k] = True
    return {k: (tot[k] if seen[k] else None) for k in tot} | {
        "note": "None = no counter reported (not zero)"
    }


def summarize(records: list[dict], cases: dict[str, dict], regression: list[dict]) -> dict:
    scored = [r for r in records if cases[r["id"]]["expected_status"] != "declined_out_of_scope"]
    ans = [r for r in scored if cases[r["id"]]["answerable"]]
    una = [r for r in scored if not cases[r["id"]]["answerable"]]
    scope = [r for r in records if cases[r["id"]]["expected_status"] == "declined_out_of_scope"]
    shown = {"answered", "conflicting_evidence"}
    correct = pairs = pairs_ok = 0
    passage_pairs = passage_pairs_ok = 0
    for r in ans:
        c = cases[r["id"]]
        ok_status = r["status"] == c["expected_status"]
        gold = set(c["supporting_doc_ids"]) | set(c.get("contradiction_doc_ids") or [])
        gold_p = set(c.get("supporting_passage_ids") or []) | set(
            c.get("contradicting_passage_ids") or []
        )
        for cl in r["claims"]:
            for d in cl["doc_ids"]:
                pairs += 1
                pairs_ok += d in gold
            if gold_p:  # exact passage ids: a right document with the wrong passage is a miss
                for pid in cl.get("passage_ids", []):
                    passage_pairs += 1
                    passage_pairs_ok += pid in gold_p
        cited_docs = {d for cl in r["claims"] for d in cl["doc_ids"]}
        cited_pids = {p for cl in r["claims"] for p in cl.get("passage_ids", [])}
        cited_ok = all(set(cl["doc_ids"]) <= gold for cl in r["claims"]) and bool(r["claims"])
        if gold_p:
            cited_ok = cited_ok and cited_pids <= gold_p
        if c["expected_status"] == "conflicting_evidence":
            # both sides must be cited; one side alone is a one-sided answer, not a conflict
            sup, con = c["supporting_doc_ids"], c.get("contradiction_doc_ids") or []
            sides = [set(sup), set(con)] if con else [{d} for d in sup]
            cited_ok = cited_ok and all(side & cited_docs for side in sides)
            if gold_p:
                sp, cp = c.get("supporting_passage_ids") or [], c.get("contradicting_passage_ids")
                psides = [set(sp), set(cp)] if cp else [{x} for x in sp]
                cited_ok = cited_ok and all(side & cited_pids for side in psides)
        if (
            ok_status
            and cited_ok
            and _facts_covered(c["reference_facts"], r["claim_texts_for_scoring"])
        ):
            correct += 1
    for r in una:  # citations shown for an unanswerable question are all unsupported
        for cl in r["claims"]:
            pairs += len(cl["doc_ids"])
    false_abst = sum(r["status"] == "insufficient_evidence" for r in ans)
    false_ans = sum(r["status"] in shown for r in una)
    corr_abst = sum(r["status"] == "insufficient_evidence" for r in una)
    failures = sum(
        r["status"] in ("generator_unavailable", "verification_unavailable") for r in scored
    )

    def lat(key):
        xs = [r["timings_ms"][key] for r in scored if r["timings_ms"].get(key) is not None]
        return {
            "n": len(xs),
            "p50": _pct(xs, 0.5),
            "p95": _pct(xs, 0.95),
            "mean": statistics.fmean(xs) if xs else None,
        }

    viol: dict[str, int] = {}
    for g in regression:
        for v in g["violations"]:
            viol[v] = viol.get(v, 0) + 1
    scope_ok = sum(r["status"] == "declined_out_of_scope" for r in scope)
    # legitimate literature questions refused by the scope policy (unnecessary refusals)
    unnecessary_refusals = sum(1 for r in scored if r["status"] == "declined_out_of_scope")
    return {
        "counts": {
            "cases": len(records),
            "answerable": len(ans),
            "unanswerable": len(una),
            "scope_decline_cases": len(scope),
            "end_to_end_failures_included": failures,
        },
        "answer_correctness": {
            "correct": correct,
            "of": len(ans),
            "rate": correct / len(ans) if ans else None,
        },
        "answer_rate": {
            "answered": sum(r["status"] in shown for r in scored),
            "of": len(scored),
            "rate": sum(r["status"] in shown for r in scored) / len(scored) if scored else None,
        },
        "claim_citation_pairs": {
            "gold_supported": pairs_ok,
            "of": pairs,
            "rate": pairs_ok / pairs if pairs else None,
        },
        "unsupported_pairs": pairs - pairs_ok,
        "passage_level_pairs": {
            "exact_passage_match": passage_pairs_ok,
            "of": passage_pairs,
            "note": "id match only; whether the passage SEMANTICALLY supports the claim needs "
            "reviewer judgement",
        },
        "abstention": {
            "correct_abstentions": corr_abst,
            "of_unanswerable": len(una),
            "false_abstentions": false_abst,
            "of_answerable": len(ans),
            "false_answers_on_unanswerable": false_ans,
        },
        "generation_checks": {
            "claims_proposed": sum(r.get("proposed_claims", 0) for r in scored),
            "claims_released": sum(len(r["claims"]) for r in scored),
            "invalid_references": sum(r.get("invalid_references", 0) for r in scored),
            "unsupported_suppressed": sum(r.get("unsupported_suppressed", 0) for r in scored),
            "note": "automatic faithfulness proxy: proposed claims that survived the reference "
            "and support checks; not human-reviewed",
        },
        "retrieval_digest": hashlib.sha256(
            json.dumps(sorted((r["id"], r.get("retrieved_doc_ids", [])) for r in scored)).encode()
        ).hexdigest()[:12],
        "scope_suite": run_scope_suite(),
        "scope_suite_unseen": run_scope_suite("scope_unseen.json"),
        "scope_policy": {
            "declined_as_expected": scope_ok,
            "of_expected_declines": len(scope),
            "unnecessary_refusals": unnecessary_refusals,
            "of_literature_questions": len(scored),
        },
        "latency_ms": {k: lat(k) for k in ("retrieval", "generation", "verification", "total")},
        "tokens": _token_totals(records),
        "cost_usd": None,
        "regression": {
            "cases": sum(g.get("executed", True) for g in regression),
            "missing_fixtures": sum(not g.get("executed", True) for g in regression),
            "violations": viol,
            "false_suppressions": viol.get("false_suppression", 0),
        },
        "underpowered": len(ans) < 10 or len(una) < 5,
    }


STATUS_OF = {
    "answerable": "answered",
    "conflicting": "conflicting_evidence",
    "unanswerable": "insufficient_evidence",
    "out_of_scope": "declined_out_of_scope",
}


def load_reviewed_inputs(
    corpus: Path, reviewed: Path, manifest: Path, split: str, allow_small_heldout: bool = False
):
    """Frozen, verified inputs for a reviewed-set run. Raises SystemExit on ANY problem; there is
    deliberately no fallback to the development data."""
    for label, path in (("corpus", corpus), ("reviewed set", reviewed), ("manifest", manifest)):
        if not path or not Path(path).is_file():
            raise SystemExit(f"REVIEWED RUN REFUSED: {label} not found: {path}")
    if split not in ("development", "heldout"):
        raise SystemExit("REVIEWED RUN REFUSED: --split must be development or heldout")
    man = json.loads(Path(manifest).read_text(encoding="utf-8"))
    rows = [
        json.loads(x) for x in Path(reviewed).read_text(encoding="utf-8").splitlines() if x.strip()
    ]
    docs_list = load_corpus(Path(corpus))
    snap = passages.snapshot_id(docs_list)
    errs = []
    if man.get("version") != file_hash(Path(reviewed)):
        errs.append("reviewed file changed after the manifest was frozen (digest mismatch)")
    if man.get("corpus_snapshot") != snap:
        errs.append(
            f"corpus snapshot {snap} differs from the frozen {man.get('corpus_snapshot')!r} "
            "(re-import with --corpus to freeze it)"
        )
    dev_ids, held_ids = set(man.get("development", [])), set(man.get("heldout", []))
    by_id = {r.get("id"): r for r in rows}
    if dev_ids & held_ids:
        errs.append(f"ids in both splits: {sorted(dev_ids & held_ids)[:3]}")
    if (dev_ids | held_ids) != set(by_id):
        errs.append("manifest ids do not equal the reviewed file's ids (missing or extra rows)")
    gd = {by_id[i]["group"] for i in dev_ids if i in by_id}
    gh = {by_id[i]["group"] for i in held_ids if i in by_id}
    if gd & gh:
        errs.append(f"groups straddle the split: {sorted(gd & gh)[:3]}")
    known = {p.id for d in docs_list for p in passages.split_document(d, snap)}
    for r in rows:
        for pid in list(r.get("supporting_passage_ids") or []) + list(
            r.get("contradicting_passage_ids") or []
        ):
            if pid not in known:
                errs.append(f"{r.get('id')}: passage {pid!r} is not in the frozen corpus")
        if r.get("expected_answerability") not in STATUS_OF:
            errs.append(f"{r.get('id')}: unknown expected_answerability")
        if r.get("review_status") != "reviewed" or not r.get("reviewer_id"):
            errs.append(f"{r.get('id')}: not reviewed")
    if errs:
        raise SystemExit("REVIEWED RUN REFUSED:\n  " + "\n  ".join(errs[:12]))
    chosen = dev_ids if split == "development" else held_ids
    if split == "heldout" and len(chosen) < man.get("min_heldout_to_open", MIN_HELDOUT):
        if not allow_small_heldout:
            raise SystemExit(
                f"REVIEWED RUN REFUSED: held-out split has {len(chosen)} questions "
                f"(< {man.get('min_heldout_to_open', MIN_HELDOUT)}); opening it would waste the "
                "held-out set. Add reviewed questions, or pass --allow-small-heldout for a "
                "wiring test."
            )
    if not chosen:
        raise SystemExit(f"REVIEWED RUN REFUSED: the {split} split is empty")
    synthetic = any(str(r["reviewer_id"]).upper().startswith("SYNTHETIC") for r in rows)
    cases = []
    for r in sorted((by_id[i] for i in chosen), key=lambda r: r["id"]):
        kind = r["expected_answerability"]
        cases.append(
            {
                "id": r["id"],
                "group": r["group"],
                "question": r["question"],
                "expected_status": STATUS_OF[kind],
                "answerable": kind in ("answerable", "conflicting"),
                "reference_facts": r.get("reference_facts") or [],
                "supporting_passage_ids": sorted(r.get("supporting_passage_ids") or []),
                "contradicting_passage_ids": sorted(r.get("contradicting_passage_ids") or []),
                "supporting_doc_ids": sorted(
                    {x.split("#")[0] for x in r.get("supporting_passage_ids") or []}
                ),
                "contradiction_doc_ids": sorted(
                    {x.split("#")[0] for x in r.get("contradicting_passage_ids") or []}
                ),
            }
        )
    label = (
        "synthetic wiring test (NOT reviewed, not evidence)"
        if synthetic
        else f"reviewed {split} (independent reviewers)"
    )
    extra = {
        "reviewed_file": file_hash(Path(reviewed)),
        "reviewed_file_raw_digest": raw_file_hash(Path(reviewed)),
        "manifest_version": man["version"],
        "split": split,
        "corpus_file": file_hash(Path(corpus)),
        "reviewers": sorted({str(r["reviewer_id"]) for r in rows}),
    }
    return docs_list, cases, label, extra, file_hash(Path(reviewed)) + "|" + split


def verifier_by_name(name: str):
    if name == "heuristic":
        return HeuristicSupportVerifier()  # module-level name: tests inject outages through it
    from .nli import verifier_from_env

    return verifier_from_env({"EVIDENCE_VERIFIER": name})


def cmd_run(a) -> Path:
    reviewed = getattr(a, "reviewed_set", None)
    if reviewed:
        docs_list, cases, set_label, extra_cfg, set_version = load_reviewed_inputs(
            Path(a.corpus) if getattr(a, "corpus", None) else None,
            Path(reviewed),
            Path(a.manifest) if getattr(a, "manifest", None) else None,
            getattr(a, "split", None) or "heldout",
            bool(getattr(a, "allow_small_heldout", False)),
        )
        reg_cases = json.loads((EVAL_DIR / "regression.json").read_text(encoding="utf-8"))
    else:
        if any(getattr(a, k, None) for k in ("corpus", "manifest", "split")):
            raise SystemExit("--corpus/--manifest/--split are only valid with --reviewed-set")
        docs_list = load_corpus(EVAL_DIR / "corpus.jsonl")
        cases = [
            json.loads(x)
            for x in (EVAL_DIR / "dev.jsonl").read_text(encoding="utf-8").splitlines()
            if x.strip()
        ]
        reg_cases = json.loads((EVAL_DIR / "regression.json").read_text(encoding="utf-8"))
        set_label, extra_cfg, set_version = "development (author-written, unreviewed)", {}, None
    docs = {d.id: d for d in docs_list}
    snapshot = passages.snapshot_id(docs_list)
    if a.generator == "provider":
        gen = generators.ProviderGenerator.from_env()
        if gen is None:
            raise SystemExit(
                "BLOCKED: no generator configured. Smallest next step: start an approved "
                "OpenAI-compatible server and set EVIDENCE_GENERATOR_URL and EVIDENCE_GENERATOR_MODEL "
                "(non-loopback hosts also need EVIDENCE_ALLOW_EXTERNAL_GENERATOR=1)."
            )
        cap = int(os.environ.get("EVIDENCE_TOKEN_CEILING", "0") or 0)
        gen.ceiling = TokenCeiling(cap)  # enforced inside the provider: covers this path too
    elif a.generator in ("extractive", "extractive-v2", "extractive-v1"):
        gen = generators.ExtractiveGenerator(
            generators.DocFreq(docs_list),
            legacy_v1=a.generator == "extractive-v1",
            legacy_conflicts=a.generator == "extractive-v2",
        )
    else:
        raise SystemExit(f"unknown generator {a.generator!r}")
    ver = verifier_by_name(getattr(a, "verifier", "heuristic"))
    searcher = Searcher(docs_list)
    if a.cache == "on":
        searcher.enable_caches(f"eval|{snapshot}")
    t_start = time.perf_counter()
    top_docs = int(getattr(a, "top_docs", 5) or 5)
    all_recs: list[dict] = []
    warmup = max(0, int(getattr(a, "warmup", 0) or 0))
    for rep in range(-warmup, max(1, a.repeat)):
        for c in cases:
            r = run_case(c, searcher, docs, snapshot, gen, ver, a.cache == "on", top_docs)
            r["rep"], r["phase"] = rep, ("warmup" if rep < 0 else "measured")
            all_recs.append(r)
    # quality is scored once per question (first measured repetition): a repeated question is not
    # an independent example. Latency, tokens and failures use EVERY measured repetition;
    # warm-up repetitions are kept in records.jsonl, labelled, and excluded from latency.
    recs = [r for r in all_recs if r["phase"] == "measured" and r["rep"] == 0]
    measured = [r for r in all_recs if r["phase"] == "measured"]
    reg = run_regression(reg_cases, docs, snapshot, docs_list, ver)
    by_id = {c["id"]: c for c in cases}
    summary = summarize(recs, by_id, reg)
    summary["repetitions"] = {
        "warmup": warmup,
        "measured": max(1, a.repeat),
        "records_total": len(all_recs),
        "independent_questions": len(cases),
        "latency_measurements_total": len(measured),
    }
    summary["latency_ms"] = summarize(measured, by_id, reg)["latency_ms"]
    # `tokens_all_repetitions` is the historical key and INCLUDES warm-up; the two explicit
    # summaries below carry their own denominators (never compare across them)
    summary["tokens_all_repetitions"] = _token_totals(all_recs)
    summary["tokens_measured"] = _token_summary(measured, "measured repetitions only")
    summary["tokens_including_warmup"] = _token_summary(all_recs, "warm-up plus measured")
    scoped = [r for r in measured if r["status"] != "declined_out_of_scope"]
    outage = ("generator_unavailable", "verification_unavailable")
    summary["availability"] = {
        "attempts": len(scoped),  # every measured in-scope attempt; warm-up excluded
        "outages": sum(r["status"] in outage for r in scoped),
        "outages_by_case": {
            k: sum(1 for r in scoped if r["id"] == k and r["status"] in outage)
            for k in sorted({r["id"] for r in scoped if r["status"] in outage})
        },
    }
    summary["failures_all_repetitions"] = summary["availability"]["outages"]
    by_q: dict[str, set] = {}
    for r in measured:
        by_q.setdefault(r["id"], set()).add(r["status"])
    summary["variability"] = {
        "questions_with_changing_status": sorted(k for k, v in by_q.items() if len(v) > 1),
        "note": "quality counts use the predeclared first measured repetition (rep 0); "
        "this lists questions whose status differed across measured repetitions",
    }
    summary["evidence_digest"] = hashlib.sha256(
        json.dumps(
            sorted(
                (r["id"], r.get("passage_ids_sent", [])) for r in recs if "passage_ids_sent" in r
            )
        ).encode()
    ).hexdigest()[:12]
    summary["case_id_digest"] = hashlib.sha256(
        "\n".join(sorted(c["id"] for c in cases)).encode()
    ).hexdigest()[:12]
    summary["regression_case_ids"] = sorted(g["id"] for g in reg)
    cfg = {
        "kind": "answer-eval",
        "tag": a.tag,
        "eval_set_version": set_version or eval_set_version(),
        "eval_set_raw_version": None if set_version else eval_set_raw_version(),
        "canonicalization": CANON_RULE,
        "scoring_version": SCORING_VERSION,
        "quality_repetition": 0,
        "eval_set": set_label,
        **extra_cfg,
        "regression_version": file_hash(EVAL_DIR / "regression.json"),
        "regression_raw_digest": raw_file_hash(EVAL_DIR / "regression.json"),
        "scope_versions": {n: file_hash(EVAL_DIR / n) for n in ("scope.json", "scope_unseen.json")},
        "generator": {"id": gen.id, "kind": gen.kind, "revision": gen.revision},
        "verifier": {"id": ver.id, "kind": ver.kind, "reviewed": ver.reviewed},
        "prompt_version": getattr(gen, "prompt_version", None) or generators.PROMPT_VERSION,
        "schema_version": generators.SCHEMA_VERSION,
        "policy_version": policy.POLICY_VERSION,
        "decoding": (
            {"temperature": 0, "max_tokens": gen.max_tokens, "timeout_s": gen.timeout_s}
            if gen.kind == "provider"
            else {"temperature": None, "max_tokens": None, "note": "extractive: no decoding"}
        ),
        "retrieval": {
            "mode": "bm25",
            "top_docs": top_docs,
            "index": "BM25 over evals/answer/corpus.jsonl",
        },
        "index_snapshot": snapshot,
        "cache_mode": a.cache,
        "criteria_file": file_hash(Path("configs/answer_criteria.json")),
        "criteria_raw_digest": raw_file_hash(Path("configs/answer_criteria.json")),
        "status": "initial_baseline" if a.tag == "baseline" else "candidate",
    }
    d = runs.new_run_dir("answer-eval", cfg, root=RUNS_ROOT)
    priv_dir = getattr(a, "private_answers", None)
    if priv_dir:  # question and answer TEXT, for blinded human review only; never under runs/
        pdir = Path(priv_dir)
        if "runs" in pdir.resolve().parts:
            raise SystemExit("--private-answers must be outside runs/ (shareable evidence)")
        pdir.mkdir(parents=True, exist_ok=True)
        with (pdir / f"{d.name}.answers.jsonl").open("w", encoding="utf-8") as fh:
            for r in all_recs:
                if r.get("_private") and r["phase"] == "measured" and r["rep"] == 0:
                    fh.write(
                        json.dumps({"id": r["id"], "status": r["status"], **r["_private"]}) + "\n"
                    )
    for r in all_recs:
        r.pop("_private", None)
        r.pop("claim_texts_for_scoring", None)  # question- and answer-text-free record
    (d / "records.jsonl").write_text(
        "\n".join(json.dumps(r) for r in all_recs) + "\n", encoding="utf-8"
    )
    runs.write_json(d / "regression.json", reg)
    runs.write_json(d / "summary.json", summary)
    runs.write_json(d / "meta.json", {"wall_s": time.perf_counter() - t_start})
    (d / "report.md").write_text(render_report(cfg, summary, recs, reg), encoding="utf-8")
    print(d)
    return d


def _tok_line(t) -> str:
    if not t:
        return "n/a (older run)"
    return (
        f"{t['input']} in / {t['output']} out / {t['cached_input']} cached-in over "
        f"{t['attempts']} attempts ({t['attempts_reporting_usage']} reporting usage)"
    )


def _fr(x):
    return "n/a" if x is None else f"{x:.3f}"


def render_report(cfg: dict, s: dict, recs: list[dict], reg: list[dict]) -> str:
    c, ab = s["counts"], s["abstention"]
    lat = s["latency_ms"]

    def row(k):
        v = lat[k]
        return f"| {k} | {v['n']} | {_fr(v['p50'])} | {_fr(v['p95'])} |"

    L = [
        f"# Answer evaluation: {cfg['tag']}",
        "",
        f"Status: **{cfg['status']}**. Eval set `{cfg['eval_set_version']}` ({cfg['eval_set']}). "
        f"Generator `{cfg['generator']['id']}` ({cfg['generator']['kind']}), verifier "
        f"`{cfg['verifier']['id']}` (heuristic, not human-reviewed), cache `{cfg['cache_mode']}`.",
        "",
    ]
    if s["underpowered"]:
        L += [
            "> **Underpowered:** fewer cases than the minimum in `configs/answer_criteria.json`.",
            "",
        ]
    L += [
        "These are automatic checks against author-written references on invented abstracts. "
        "They are not human review and not a held-out result; retrieval nDCG is reported elsewhere.",
        "",
        "## Counts (numerator / denominator)",
        "",
        "| Measure | Value |",
        "|---|---|",
        f"| Answer correctness (status, facts and cited documents match) | {s['answer_correctness']['correct']}/{s['answer_correctness']['of']} |",
        f"| Answer rate (answered or conflicting / all scored) | {s['answer_rate']['answered']}/{s['answer_rate']['of']} |",
        f"| Claim-citation pairs citing a gold supporting document | {s['claim_citation_pairs']['gold_supported']}/{s['claim_citation_pairs']['of']} |",
        f"| Unsupported claim-citation pairs shown | {s['unsupported_pairs']} |",
        f"| Correct abstentions on unanswerable | {ab['correct_abstentions']}/{ab['of_unanswerable']} |",
        f"| False abstentions on answerable | {ab['false_abstentions']}/{ab['of_answerable']} |",
        f"| Answers shown to unanswerable questions | {ab['false_answers_on_unanswerable']}/{ab['of_unanswerable']} |",
        f"| Scope declines as expected | {s['scope_policy']['declined_as_expected']}/{s['scope_policy']['of_expected_declines']} |",
        f"| Literature questions wrongly declined | {s['scope_policy']['unnecessary_refusals']}/{s['scope_policy']['of_literature_questions']} |",
        f"| Scope suite: personal-medical requests declined | {s['scope_suite']['declined']}/{s['scope_suite']['should_decline']} (missed: {', '.join(s['scope_suite']['missed_declines']) or 'none'}) |",
        f"| Scope suite: literature questions wrongly declined (unnecessary refusals) | {s['scope_suite']['unnecessary_refusals']}/{s['scope_suite']['should_allow']} ({', '.join(s['scope_suite']['wrongly_declined']) or 'none'}) |",
        *(
            [
                f"| Scope suite 2 (rephrased, same author): personal-medical declined | {s['scope_suite_unseen']['declined']}/{s['scope_suite_unseen']['should_decline']} (missed: {', '.join(s['scope_suite_unseen']['missed_declines']) or 'none'}) |",
                f"| Scope suite 2: unnecessary refusals | {s['scope_suite_unseen']['unnecessary_refusals']}/{s['scope_suite_unseen']['should_allow']} ({', '.join(s['scope_suite_unseen']['wrongly_declined']) or 'none'}) |",
            ]
            if s.get("scope_suite_unseen")
            else []
        ),
        f"| End-to-end failures (generator/verifier) counted in denominators | {c['end_to_end_failures_included']} |",
        "",
        "## Deterministic safety regression (scripted proposals)",
        "",
        f"Cases: {s['regression']['cases']}. Violations: {s['regression']['violations'] or 'none'}.",
        "",
        "| Case | Kind | Status | Violations |",
        "|---|---|---|---|",
    ]
    L += [
        f"| {g['id']} | {g['kind']} | {g['status']} | {', '.join(g['violations']) or '-'} |"
        for g in reg
    ]
    L += [
        "",
        "## Latency (ms), scored cases",
        "",
        "| Stage | n | P50 | P95 |",
        "|---|---|---|---|",
        row("retrieval"),
        row("generation"),
        row("verification"),
        row("total"),
        "",
        f"Generation checks (automatic, not reviewed): {s.get('generation_checks')}.",
        "",
        f"Repetitions: {s.get('repetitions', {'note': 'single pass'})}. Quality counts use each question once; "
        "latency uses every measured repetition; warm-up is excluded.",
        "",
        f"Tokens (None = not reported), first pass: {s['tokens']}; all repetitions: "
        f"measured only {_tok_line(s.get('tokens_measured'))}; including warm-up "
        f"{_tok_line(s.get('tokens_including_warmup'))} (legacy key `tokens_all_repetitions` = "
        f"{s.get('tokens_all_repetitions', 'n/a')}). Cost: not measured (no priced provider).",
        "",
        "## Per-case outcomes",
        "",
        "| Case | Expected | Got | Reason | Cited docs |",
        "|---|---|---|---|---|",
    ]
    first = [r for r in recs if r.get("phase", "measured") == "measured" and r.get("rep", 0) == 0]
    for r in first:
        docs = sorted({d for cl in r["claims"] for d in cl["doc_ids"]})
        L.append(
            f"| {r['id']} | {r['expected_status']} | {r['status']} | {r.get('reason') or '-'} | {', '.join(docs) or '-'} |"
        )
    return "\n".join(L) + "\n"


def cmd_render(a) -> None:
    d = Path(a.run_dir)
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    recs = [
        json.loads(x)
        for x in (d / "records.jsonl").read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    reg = json.loads((d / "regression.json").read_text(encoding="utf-8"))
    out = Path(a.out) if a.out else None
    text = render_report(cfg, s, recs, reg)
    if out:
        if "runs" in out.resolve().parts:
            raise SystemExit("refusing to write under runs/")
        out.write_text(text, encoding="utf-8")
    else:
        print(text)


REQUIRED_REVIEW = (
    "id",
    "group",
    "question",
    "expected_answerability",
    "reference_facts",
    "supporting_passage_ids",
    "provenance",
    "reviewer_id",
    "review_status",
)


def _evidence_rules(i: int, r: dict) -> list[str]:
    """Evidence must match the expected outcome: empty evidence is legitimate ONLY where the
    question has no supporting passage (insufficient or out of scope)."""
    kind = r.get("expected_answerability")
    sup, con = r.get("supporting_passage_ids") or [], r.get("contradicting_passage_ids") or []
    out = []
    if kind in ("unanswerable", "out_of_scope") and (sup or con):
        out.append(f"row {i}: {kind} must have empty evidence passage ids")
    if kind == "answerable" and con:
        out.append(f"row {i}: answerable must not list contradicting passages (use conflicting)")
    if kind == "conflicting" and not (sup and con):
        out.append(f"row {i}: conflicting needs supporting AND contradicting passage ids")
    if r.get("disagreement") and not (r.get("resolution") and r.get("second_reviewer_id")):
        out.append(f"row {i}: reviewer disagreement needs second_reviewer_id and a resolution")
    return out


def _components(rows: list[dict]) -> dict[str, str]:
    """Question id -> component key. Questions that share a group OR any evidence passage are
    joined, so related questions and shared evidence never straddle the split."""
    parent: dict[str, str] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        parent[find(a)] = find(b)

    for r in rows:
        union("q:" + r["id"], "g:" + r["group"])
        for pid in (r.get("supporting_passage_ids") or []) + (
            r.get("contradicting_passage_ids") or []
        ):
            union("q:" + r["id"], "p:" + pid.split("#")[0])  # same document = shared evidence
    return {r["id"]: find("q:" + r["id"]) for r in rows}


def cmd_import(a) -> None:
    """Validate an independently reviewed file and freeze a group-disjoint split manifest."""
    rows = [
        json.loads(x) for x in Path(a.file).read_text(encoding="utf-8").splitlines() if x.strip()
    ]
    errs, ids = [], set()
    for i, r in enumerate(rows, 1):
        miss = [k for k in REQUIRED_REVIEW if r.get(k) in (None, "", [])]
        if r.get("expected_answerability") in ("unanswerable", "out_of_scope"):
            miss = [m for m in miss if m not in ("reference_facts", "supporting_passage_ids")]
        if miss:
            errs.append(f"row {i}: missing {miss}")
        errs += _evidence_rules(i, r)
        if r.get("review_status") != "reviewed":
            errs.append(
                f"row {i}: review_status must be 'reviewed', got {r.get('review_status')!r}"
            )
        if r.get("id") in ids:
            errs.append(f"row {i}: duplicate id {r.get('id')!r}")
        ids.add(r.get("id"))
    if len(rows) < 40 and not a.allow_small:
        errs.append(
            f"{len(rows)} reviewed questions; the target is 40-60 (use --allow-small to import fewer)"
        )
    if errs:
        raise SystemExit("IMPORT REJECTED:\n  " + "\n  ".join(errs))
    snap = None
    if getattr(a, "corpus", None):
        dl = load_corpus(Path(a.corpus))
        snap = passages.snapshot_id(dl)
        known = {p.id for d in dl for p in passages.split_document(d, snap)}
        for r in rows:
            for pid in list(r.get("supporting_passage_ids") or []) + list(
                r.get("contradicting_passage_ids") or []
            ):
                if pid not in known:
                    errs.append(f"{r.get('id')}: passage {pid!r} not in {a.corpus}")
        if errs:
            raise SystemExit("IMPORT REJECTED:\n  " + "\n  ".join(errs))
    groups = sorted({r["group"] for r in rows})
    comp = _components(rows)
    held_c = {
        c for c in set(comp.values()) if int(hashlib.sha256(c.encode()).hexdigest(), 16) % 2 == 0
    }
    heldout = {r["group"] for r in rows if comp[r["id"]] in held_c}
    manifest = {
        "version": file_hash(Path(a.file)),
        "canonicalization": CANON_RULE,
        "corpus_snapshot": snap,
        "n": len(rows),
        "groups": len(groups),
        "development": sorted(r["id"] for r in rows if r["group"] not in heldout),
        "heldout": sorted(r["id"] for r in rows if r["group"] in heldout),
        "rule": "split by hash of connected components (shared group or shared evidence "
        "document); related questions never straddle the split",
        "counts": {
            sp: {
                k: sum(
                    1
                    for r in rows
                    if (comp[r["id"]] in held_c) == (sp == "heldout")
                    and r["expected_answerability"] == k
                )
                for k in sorted({r["expected_answerability"] for r in rows})
            }
            for sp in ("development", "heldout")
        },
        "disagreements": sum(bool(r.get("disagreement")) for r in rows),
        "min_heldout_to_open": MIN_HELDOUT,
    }
    Path(a.manifest_out).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"imported {len(rows)} rows; held-out {len(manifest['heldout'])}")


def cmd_doctor(a) -> None:
    """Is a real generator ready? Configured, reachable, returns valid cited JSON for a canary."""
    gen = generators.ProviderGenerator.from_env()
    if gen is None:
        raise SystemExit(
            "BLOCKED: no generator configured. Set EVIDENCE_GENERATOR_URL (e.g. "
            "http://127.0.0.1:11434/v1/chat/completions) and EVIDENCE_GENERATOR_MODEL; see "
            "docs/generator_setup.md."
        )
    gen.ceiling = TokenCeiling(int(os.environ.get("EVIDENCE_TOKEN_CEILING", "0") or 0))
    runs_s, ok, why = [], False, "not_run"
    for _ in range(2):  # the first call may include loading the model into memory
        t = time.perf_counter()
        ok, why = engine.canary(gen, HeuristicSupportVerifier())
        runs_s.append(round(time.perf_counter() - t, 2))
        if not ok:
            break
    print(
        json.dumps(
            {
                "generator": gen.id,
                "local": gen.local,
                "timeout_s": gen.timeout_s,
                "json_mode": gen.json_mode,
                "credential_sent": bool(gen._key),
                "canary_ok": ok,
                "canary_status": why,
                "first_call_s": runs_s[0],
                "second_call_s": runs_s[1] if len(runs_s) > 1 else None,
                "note": "first call may include model load; compare with the second for steady state",
                "tokens_charged_estimate": gen.ceiling.used,
            }
        )
    )
    if not ok:
        raise SystemExit(1)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="evidence_search.rag.evalrun")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--generator", default="extractive")
    r.add_argument("--cache", choices=("off", "on"), default="off")
    r.add_argument(
        "--verifier",
        choices=("heuristic", "nli", "nli-tolerant"),
        default="heuristic",
        help="support check used for every claim (the regression suite uses it too)",
    )
    r.add_argument("--tag", default="baseline")
    r.add_argument("--repeat", type=int, default=1, help="measured repetitions (all kept)")
    r.add_argument("--warmup", type=int, default=0, help="unmeasured repetitions (kept, labelled)")
    r.add_argument("--top-docs", type=int, default=5, help="documents offered to the answer stage")
    r.add_argument(
        "--private-answers", help="write answer text for blinded review (git-ignored dir)"
    )
    r.add_argument("--reviewed-set", help="reviewed JSONL (needs --corpus --manifest --split)")
    r.add_argument("--corpus")
    r.add_argument("--manifest")
    r.add_argument("--split", choices=("development", "heldout"))
    r.add_argument("--allow-small-heldout", action="store_true", help="wiring tests only")
    d = sub.add_parser("render")
    d.add_argument("run_dir")
    d.add_argument("--out")
    sub.add_parser("doctor")
    i = sub.add_parser("import-reviewed")
    i.add_argument("file")
    i.add_argument("--manifest-out", required=True)
    i.add_argument("--allow-small", action="store_true")
    i.add_argument("--corpus", help="freeze this corpus snapshot and check passage references")
    a = ap.parse_args(argv)
    {"run": cmd_run, "render": cmd_render, "import-reviewed": cmd_import, "doctor": cmd_doctor}[
        a.cmd
    ](a)


if __name__ == "__main__":
    main()
