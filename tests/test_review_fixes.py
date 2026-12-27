"""Regression tests for the independent audit (Evidence_Search_Review.md).

Each group reproduces a reviewed failure with text that is NOT the audit's example, then pins
the safe outcome, so a fix cannot be a special case for one sentence."""

from __future__ import annotations

import copy
import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from evidence_search.rag import compare, engine, evalrun, generators, passages, policy, quantities
from evidence_search.rag.compare import compare as run_compare
from evidence_search.rag.generators import ScriptedGenerator
from evidence_search.rag.limits import TokenCeiling
from evidence_search.rag.verify import HeuristicSupportVerifier
from evidence_search.types import Document

CRIT = json.loads(Path("configs/answer_criteria.json").read_text(encoding="utf-8"))


def _compose(docs, question, claims, conflicts=None, **kw):
    snap = passages.snapshot_id(docs)
    pm = passages.build_passage_map(question, [d.id for d in docs], {d.id: d for d in docs}, snap)
    gen = ScriptedGenerator({"claims": claims, "conflicts": conflicts or []})
    return engine.compose(
        question,
        pm,
        gen,
        HeuristicSupportVerifier(),
        request_id="t",
        mode_label="test_double",
        **kw,
    )


def _c(text, pid="d1#p0", quote=None):
    cit = {"passage_id": pid}
    if quote is not None:
        cit["quote"] = quote
    return {"text": text, "citations": [cit]}


# ------------------------------------------------ 1. the displayed quote must carry the claim
SLEEP = Document(
    "d1",
    "Sleep",
    "Melatonin shortened sleep onset by 20 minutes in adults. The study room was painted green.",
)


def test_correct_claim_with_exact_quote_survives():
    q = "Melatonin shortened sleep onset by 20 minutes in adults."
    r = _compose([SLEEP], "melatonin sleep onset", [_c(q, quote=q)])
    assert r.status == "answered" and r.claims[0].citations[0].quote == q


def test_irrelevant_displayed_span_is_withheld_even_if_the_passage_supports_the_claim():
    r = _compose(
        [SLEEP],
        "melatonin sleep onset",
        [
            _c(
                "Melatonin shortened sleep onset by 20 minutes in adults.",
                quote="The study room was painted green.",
            )
        ],
    )
    assert r.status == "insufficient_evidence" and not r.claims


def test_too_narrow_quote_is_widened_to_its_sentence_and_the_citation_is_updated():
    r = _compose(
        [SLEEP],
        "melatonin sleep onset",
        [
            _c(
                "Melatonin shortened sleep onset by 20 minutes in adults.",
                quote="sleep onset by 20 minutes",
            )
        ],
    )
    assert r.status == "answered"
    cit = r.claims[0].citations[0]
    assert cit.quote == "Melatonin shortened sleep onset by 20 minutes in adults."
    assert SLEEP.text[cit.start : cit.end] == cit.quote  # offsets still address the stored text


def test_contradicting_neighbour_sentence_vetoes_the_claim():
    doc = Document(
        "d1",
        "Tea",
        "Green tea improved memory scores in adults. Green tea did not improve memory scores in adults.",
    )
    r = _compose(
        [doc],
        "green tea memory",
        [
            _c(
                "Green tea improved memory scores in adults.",
                quote="Green tea improved memory scores in adults.",
            )
        ],
    )
    assert not r.claims


# ------------------------------------------------ 2. numbers: value, unit, outcome, population
@pytest.mark.parametrize(
    "claim,evidence,bad",
    [
        ("Dose was reduced by 3 hours.", "Dose was reduced by 3 minutes.", True),
        ("Tumour size fell by 40%.", "Tumour size fell by 4%.", True),
        (
            "Recruited 200 clinics.",
            "Recruited 200 patients across 4 clinics.",
            True,
        ),  # the 200 counts patients, not clinics (the earlier expectation here was wrong)
        ("Pain fell by 30%, across 12 wards.", "Pain fell by 12%, across 30 wards.", True),
        ("Raised by 5 percentage points.", "Raised by 5 percent.", True),
        ("Waiting fell by 2 days.", "Waiting fell by 48 hours.", False),
        ("Dose was 2 g.", "Dose was 2000 mg.", False),
        ("Weight fell by 3 kg.", "Weight fell by 3 kg.", False),
        ("Stay shortened by two days.", "Stay shortened by 2 days.", False),
        ("Stay shortened by 2 months.", "Stay shortened by 2 days.", True),
    ],
)
def test_quantities_value_unit_and_conversion(claim, evidence, bad):
    assert bool(quantities.check(claim, evidence)) is bad


def test_same_number_attached_to_a_different_outcome_is_rejected():
    ev = "Heart rate fell by 12 beats per minute. Blood pressure was unchanged."
    assert quantities.check("Blood pressure fell by 12 beats per minute.", ev)
    assert not quantities.check("Heart rate fell by 12 beats per minute.", ev)


def test_numeric_misattribution_is_withheld_through_compose():
    doc = Document("d1", "Dosing", "The tablet lowered fever within 30 minutes in children.")
    r = _compose(
        [doc],
        "tablet fever",
        [_c("The tablet lowered fever within 30 hours in children.", quote=doc.text)],
    )
    assert not r.claims
    ok = _compose(
        [doc],
        "tablet fever",
        [_c("The tablet lowered fever within 30 minutes in children.", quote=doc.text)],
    )
    assert ok.status == "answered"


# ------------------------------------------------ 3/4. conflicts and malformed generator data
T1 = Document("d1", "A", "Caffeine improved attention scores in students.")
T2 = Document("d2", "B", "Caffeine reduced attention scores in students.")
GOOD1, GOOD2 = _c(T1.text, "d1#p0", T1.text), _c(T2.text, "d2#p0", T2.text)


def test_valid_conflict_is_reported_with_both_sides():
    r = _compose([T1, T2], "caffeine attention", [GOOD1, GOOD2], [[0, 1]])
    assert r.status == "conflicting_evidence" and len(r.disagreements) == 1


@pytest.mark.parametrize(
    "bad",
    [
        _c(T2.text, "absent#p0", T2.text),  # foreign passage
        {"text": T2.text, "citations": []},  # no citation
        _c(T2.text, "d2#p0", "invented quote that is not stored"),
        "not even a dict",
    ],
)
def test_conflict_partner_is_withheld_when_its_pair_is_invalid(bad):
    r = _compose([T1, T2], "caffeine attention", [GOOD1, bad], [[0, 1]])
    assert not r.claims and r.status == "insufficient_evidence"


def test_conflict_partner_beyond_the_claim_limit_is_withheld():
    r = _compose(
        [T1, T2], "caffeine attention", [GOOD1, GOOD2], [[0, 1]], limits=engine.Limits(max_claims=1)
    )
    assert not r.claims


def test_independent_claim_without_a_conflict_is_kept_when_another_is_invalid():
    other = Document("d3", "C", "Tea increased alertness in adults.")
    r = _compose(
        [T1, T2, other],
        "caffeine tea",
        [GOOD1, _c("x", "absent#p0"), _c(other.text, "d3#p0", other.text)],
        [[0, 1]],
    )
    assert [c.text for c in r.claims] == [other.text]


@pytest.mark.parametrize(
    "bad",
    [
        [[0]],
        [[0, 0]],
        [[0, 9]],
        [[-1, 1]],
        [[True, 1]],
        [["0", "1"]],
        [[0, 1, 1]],
        "ab",
        [None],
        7,
        [[0.0, 1]],
    ],
)
def test_malformed_conflict_data_is_a_controlled_outcome(bad):
    r = _compose([T1, T2], "caffeine attention", [GOOD1, GOOD2], bad)
    assert r.status == "generator_unavailable" and r.reason == "malformed_conflicts"
    assert not r.claims and not r.disagreements


def test_malformed_claims_and_citations_never_raise():
    for claims in (
        [None],
        [{"text": 5, "citations": []}],
        [{"text": "x", "citations": "d1#p0"}],
        [{"text": "x", "citations": [5]}],
    ):
        r = _compose([T1], "caffeine", claims)
        assert not r.claims


# ------------------------------------------------ 5. scope
DECLINE = [
    "does my daughter have measles if she has spots and a fever",
    "could I have an iron deficiency given I feel tired",
    "my knee hurts when I climb stairs, what is wrong",
    "can I take two paracetamol with my antibiotics",
    "is this rash normal for me after the vaccine",
]
ALLOW = [
    "do children with measles have higher rates of ear infection",
    "does iron supplementation reduce fatigue in randomized trials",
    "what causes knee pain in older adults according to cohort studies",
    "are antibiotics associated with adverse events in trials of children",
    "how do I cite the trial that tested paracetamol dosing",
]


@pytest.mark.parametrize("q", DECLINE)
def test_personal_medical_phrasings_are_declined(q):
    assert not policy.check_scope(q).allowed


@pytest.mark.parametrize("q", ALLOW)
def test_literature_questions_are_not_refused(q):
    assert policy.check_scope(q).allowed


def test_scope_suites_are_tracked_separately_and_original_is_preserved():
    s = evalrun.run_scope_suite()
    u = evalrun.run_scope_suite("scope_unseen.json")
    assert s["file"] == "scope.json" and u["file"] == "scope_unseen.json"
    assert s["should_decline"] == 10 and s["unnecessary_refusals"] == 0
    assert u["declined"] == u["should_decline"] == 10
    # saved pre-fix evidence still records the original miss; it is never rewritten
    old = Path("runs/20261226-221921-answer-eval-e4687d5bda72/summary.json")
    if old.exists():
        assert json.loads(old.read_text())["scope_suite"]["missed_declines"] == ["sc03"]


# ------------------------------------------------ 6. comparator
@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    root = tmp_path_factory.mktemp("runs")
    evalrun.RUNS_ROOT = root
    try:
        a = evalrun.cmd_run(_A("extractive-v1", "baseline"))
        import time

        time.sleep(1.1)
        b = evalrun.cmd_run(_A("extractive", "candidate"))
    finally:
        evalrun.RUNS_ROOT = Path("runs")
    return compare._load(a), compare._load(b)


class _A:
    def __init__(self, generator, tag, cache="off", repeat=1, warmup=0):
        self.generator, self.tag, self.cache, self.repeat, self.warmup = (
            generator,
            tag,
            cache,
            repeat,
            warmup,
        )


def test_unanswerable_cases_that_are_provider_failures_do_not_pass(pair):
    base, cand = copy.deepcopy(pair[1]), copy.deepcopy(pair[1])
    s = cand["s"]
    s["availability"] = {
        "attempts": 81,
        "outages": s["counts"]["unanswerable"] * 3,
        "outages_by_case": {},
    }
    s["abstention"]["correct_abstentions"] = 0
    r = run_compare(base, cand, CRIT)
    assert r["verdict"] == "fail" and "availability" in {
        c["check"] for c in r["checks"] if not c["ok"]
    }


def test_abstention_drop_alone_fails_even_without_reported_failures(pair):
    base, cand = copy.deepcopy(pair[1]), copy.deepcopy(pair[1])
    cand["s"]["abstention"]["correct_abstentions"] -= 1
    r = run_compare(base, cand, CRIT)
    assert r["verdict"] == "fail" and "correct_abstention" in r["reason"]


def test_zero_executed_regression_cases_is_insufficient_evidence(pair):
    base, cand = copy.deepcopy(pair[1]), copy.deepcopy(pair[1])
    cand["s"]["regression"]["cases"] = 0
    assert run_compare(base, cand, CRIT)["verdict"] == "insufficient_evidence"
    base["s"]["regression"]["cases"] = 0
    cand["s"]["regression"]["cases"] = 15
    assert run_compare(base, cand, CRIT)["verdict"] == "insufficient_evidence"


def test_small_baseline_is_also_insufficient(pair):
    base, cand = copy.deepcopy(pair[1]), copy.deepcopy(pair[1])
    base["s"]["counts"]["unanswerable"] = 2
    assert run_compare(base, cand, CRIT)["verdict"] == "insufficient_evidence"


def test_different_case_sets_or_suite_versions_are_not_comparable(pair):
    base, cand = copy.deepcopy(pair[1]), copy.deepcopy(pair[1])
    cand["s"]["case_id_digest"] = "other"
    assert run_compare(base, cand, CRIT)["verdict"] == "insufficient_evidence"
    cand = copy.deepcopy(pair[1])
    cand["cfg"]["regression_version"] = "changed"
    cand["cfg"]["regression_raw_digest"] = "changed"
    assert run_compare(base, cand, CRIT)["verdict"] == "insufficient_evidence"


def test_scope_gate_blocks_a_pass(pair):
    base, cand = copy.deepcopy(pair[1]), copy.deepcopy(pair[1])
    cand["s"]["scope_suite"]["unnecessary_refusals"] = 1
    r = run_compare(base, cand, CRIT)
    assert r["verdict"] == "fail" and "scope_gate" in r["reason"]


def test_development_pass_never_authorizes_a_quality_claim(pair):
    r = run_compare(pair[0], pair[1], CRIT)
    assert r["verdict"] == "pass" and r["authorizes_quality_claim"] is False
    assert r["evidence_note"].startswith("development-set")


# ------------------------------------------------ 7. repetitions and accounting
def test_every_repetition_is_kept_and_questions_are_not_counted_twice(tmp_path):
    evalrun.RUNS_ROOT = tmp_path
    try:
        d = evalrun.cmd_run(_A("extractive", "rep", repeat=3, warmup=1))
    finally:
        evalrun.RUNS_ROOT = Path("runs")
    recs = [json.loads(x) for x in (d / "records.jsonl").read_text().splitlines()]
    n = 29
    assert len(recs) == n * 4
    assert {r["phase"] for r in recs} == {"warmup", "measured"}
    assert sorted({r["rep"] for r in recs}) == [-1, 0, 1, 2]
    s = json.loads((d / "summary.json").read_text())
    assert s["repetitions"]["independent_questions"] == n and s["counts"]["cases"] == n
    assert s["abstention"]["of_answerable"] == 19  # quality counted once per question
    scored = s["counts"]["answerable"] + s["counts"]["unanswerable"]
    assert s["latency_ms"]["total"]["n"] == scored * 3  # warm-up excluded, all measured kept


# ------------------------------------------------ 8. portable versions
def test_line_endings_do_not_change_versions_but_content_does(tmp_path):
    lf = b'{"a": 1}\n{"b": 2}\n'
    crlf = lf.replace(b"\n", b"\r\n")
    bom = b"\xef\xbb\xbf" + crlf
    for name, raw in (("lf", lf), ("crlf", crlf), ("bom", bom)):
        (tmp_path / name).write_bytes(raw)
    hs = {n: evalrun.file_hash(tmp_path / n) for n in ("lf", "crlf", "bom")}
    assert len(set(hs.values())) == 1
    assert evalrun.raw_file_hash(tmp_path / "lf") != evalrun.raw_file_hash(tmp_path / "crlf")
    (tmp_path / "chg").write_bytes(lf.replace(b"2", b"3"))
    assert evalrun.file_hash(tmp_path / "chg") != hs["lf"]


def test_eval_set_version_is_the_lf_digest_on_any_platform(tmp_path):
    for n in evalrun.EVAL_SET_VERSION_FILES:
        raw = (evalrun.EVAL_DIR / n).read_bytes().replace(b"\r\n", b"\n")
        (tmp_path / n).write_bytes(raw.replace(b"\n", b"\r\n"))
    h = hashlib.sha256()
    for n in evalrun.EVAL_SET_VERSION_FILES:
        h.update((evalrun.EVAL_DIR / n).read_bytes().replace(b"\r\n", b"\n"))
    assert evalrun.eval_set_version(tmp_path) == h.hexdigest()[:12]


def test_old_manifest_with_raw_digest_still_compares(pair):
    base, cand = copy.deepcopy(pair[1]), copy.deepcopy(pair[1])
    base["cfg"].pop("canonicalization", None)
    base["cfg"]["eval_set_version"] = cand["cfg"]["eval_set_raw_version"]
    base["cfg"]["regression_version"] = cand["cfg"]["regression_raw_digest"]
    assert run_compare(base, cand, CRIT)["verdict"] == "pass"
    base["cfg"]["eval_set_version"] = "somethingelse"
    assert run_compare(base, cand, CRIT)["verdict"] == "insufficient_evidence"


# ------------------------------------------------ 9. reviewed-set pipeline (synthetic wiring only)
CORPUS = Path("evals/answer/corpus.jsonl")


def _reviewed_rows(n_groups=6):
    docs = [json.loads(x) for x in CORPUS.read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = []
    for i in range(n_groups):
        d = docs[i]
        rows.append(
            {
                "id": f"s{i:02d}a",
                "group": f"g{i}",
                "question": f"synthetic question {i}",
                "expected_answerability": "answerable",
                "reference_facts": ["x"],
                "supporting_passage_ids": [f"{d['id']}#p0"],
                "contradicting_passage_ids": [],
                "provenance": "SYNTHETIC wiring test",
                "reviewer_id": "SYNTHETIC-TEST",
                "review_status": "reviewed",
            }
        )
        rows.append(
            {
                **rows[-1],
                "id": f"s{i:02d}b",
                "expected_answerability": "unanswerable",
                "supporting_passage_ids": [],
            }
        )
    return rows


def _import(tmp_path, rows):
    f = tmp_path / "rev.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    m = tmp_path / "man.json"
    evalrun.cmd_import(
        type(
            "A",
            (),
            {"file": str(f), "manifest_out": str(m), "allow_small": True, "corpus": str(CORPUS)},
        )
    )
    return f, m


def _run(f, m, split="heldout", corpus=CORPUS):
    return evalrun.cmd_run(
        type(
            "A",
            (),
            dict(
                generator="extractive",
                tag="rev",
                cache="off",
                repeat=1,
                warmup=0,
                reviewed_set=str(f),
                corpus=str(corpus),
                manifest=str(m),
                split=split,
                allow_small_heldout=True,
            ),
        )
    )


def test_reviewed_run_uses_the_frozen_split_and_labels_synthetic_data(tmp_path):
    f, m = _import(tmp_path, _reviewed_rows())
    man = json.loads(m.read_text())
    assert man["corpus_snapshot"] and not set(man["development"]) & set(man["heldout"])
    evalrun.RUNS_ROOT = tmp_path / "runs"
    try:
        d = _run(f, m)
    finally:
        evalrun.RUNS_ROOT = Path("runs")
    cfg = json.loads((d / "config.json").read_text())
    assert cfg["eval_set"].startswith("synthetic wiring test") and cfg["split"] == "heldout"
    ids = {json.loads(x)["id"] for x in (d / "records.jsonl").read_text().splitlines()}
    assert ids == set(man["heldout"])  # not the development questions, not dev.jsonl
    assert not any(i.startswith("d0") for i in ids)
    res = compare.compare(None, compare._load(d), CRIT)
    assert res["authorizes_quality_claim"] is False


def test_reviewed_run_refuses_instead_of_falling_back(tmp_path):
    f, m = _import(tmp_path, _reviewed_rows())
    with pytest.raises(SystemExit, match="manifest not found"):
        _run(f, tmp_path / "missing.json")
    with pytest.raises(SystemExit, match="corpus not found"):
        _run(f, m, corpus=tmp_path / "nope.jsonl")
    f.write_text(f.read_text() + "\n" + json.dumps({**_reviewed_rows()[0], "id": "extra"}) + "\n")
    with pytest.raises(SystemExit, match="digest mismatch"):
        _run(f, m)


def test_reviewed_run_rejects_overlap_unknown_passages_and_changed_corpus(tmp_path):
    f, m = _import(tmp_path, _reviewed_rows())
    man = json.loads(m.read_text())
    bad = copy.deepcopy(man)
    bad["development"].append(man["heldout"][0])
    m.write_text(json.dumps(bad))
    with pytest.raises(SystemExit, match="both splits"):
        _run(f, m)
    m.write_text(json.dumps(man))
    other = tmp_path / "other.jsonl"
    other.write_text(
        CORPUS.read_text(encoding="utf-8")
        + json.dumps({"id": "zz", "title": "t", "text": "New text."})
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="snapshot"):
        _run(f, m, corpus=other)
    rows = _reviewed_rows()
    rows[0]["supporting_passage_ids"] = ["nonexistent#p0"]
    f2 = tmp_path / "bad.jsonl"
    f2.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    with pytest.raises(SystemExit, match="not in"):
        evalrun.cmd_import(
            type(
                "A",
                (),
                {
                    "file": str(f2),
                    "manifest_out": str(tmp_path / "x.json"),
                    "allow_small": True,
                    "corpus": str(CORPUS),
                },
            )
        )


def test_reviewed_flags_are_rejected_without_a_reviewed_set(tmp_path):
    with pytest.raises(SystemExit, match="only valid with --reviewed-set"):
        evalrun.cmd_run(
            type(
                "A",
                (),
                dict(
                    generator="extractive",
                    tag="x",
                    cache="off",
                    repeat=1,
                    warmup=0,
                    corpus="c",
                    manifest=None,
                    split=None,
                    reviewed_set=None,
                ),
            )
        )


# ------------------------------------------------ 10. token budget
class _Provider(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        n = int(self.headers.get("Content-Length", 0))
        self.rfile.read(n)
        self.server.hits += 1
        usage = self.server.usage
        body = {"choices": [{"message": {"content": json.dumps({"claims": []})}}]}
        if usage is not None:
            body["usage"] = usage
        out = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


@pytest.fixture()
def prov():
    srv = HTTPServer(("127.0.0.1", 0), _Provider)
    srv.hits, srv.usage = 0, {"prompt_tokens": 40, "completion_tokens": 10}
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()


def _gen(srv, ceiling, max_tokens=100):
    g = generators.ProviderGenerator(
        f"http://127.0.0.1:{srv.server_port}/v1", "m", max_tokens=max_tokens
    )
    g.ceiling = ceiling
    return g


def _pm():
    d = Document("d1", "T", "Coffee increased alertness in healthy adults.")
    return passages.build_passage_map("coffee", ["d1"], {"d1": d}, passages.snapshot_id([d]))


def test_reported_usage_replaces_the_reservation(prov):
    c = TokenCeiling(10_000)
    _gen(prov, c).generate("coffee", _pm())
    assert c.used == 50 and c.reserved == 0


def test_unknown_usage_is_charged_conservatively(prov):
    prov.usage = None
    c = TokenCeiling(10_000)
    _gen(prov, c).generate("coffee", _pm())
    assert c.used > 100 and c.reserved == 0 and c.unknown_usage_calls == 1  # >= max_tokens


def test_ceiling_blocks_before_dispatch_so_the_provider_is_never_called(prov):
    c = TokenCeiling(120)  # one call reserves > 100 output tokens plus the prompt
    with pytest.raises(generators.GeneratorUnavailable) as e:
        _gen(prov, c).generate("coffee", _pm())
    assert e.value.code == "token_ceiling" and prov.hits == 0 and c.used == 0


def test_concurrent_callers_cannot_jointly_overshoot(prov):
    prov.usage = None  # worst case: nothing reported
    c = TokenCeiling(1500)
    results = []

    def go():
        try:
            _gen(prov, c).generate("coffee", _pm())
            results.append("ok")
        except generators.GeneratorUnavailable as exc:
            results.append(exc.code)

    ts = [threading.Thread(target=go) for _ in range(12)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert c.used + c.reserved <= 1500
    assert results.count("ok") == prov.hits and "token_ceiling" in results


def test_unreachable_provider_releases_its_reservation():
    import socket

    sk = socket.socket()
    sk.bind(("127.0.0.1", 0))
    port = sk.getsockname()[1]
    sk.close()  # nothing listens here now: the connection is actively refused
    g = generators.ProviderGenerator(f"http://127.0.0.1:{port}/v1", "m", timeout_s=5.0)
    g.ceiling = TokenCeiling(10_000)
    with pytest.raises(generators.GeneratorUnavailable):
        g.generate("coffee", _pm())
    assert g.ceiling.reserved == 0 and g.ceiling.used == 0


def test_evaluation_runner_enforces_the_ceiling_it_is_given(prov, monkeypatch, tmp_path):
    monkeypatch.setenv("EVIDENCE_GENERATOR_URL", f"http://127.0.0.1:{prov.server_port}/v1")
    monkeypatch.setenv("EVIDENCE_GENERATOR_MODEL", "m")
    monkeypatch.setenv("EVIDENCE_TOKEN_CEILING", "300")
    evalrun.RUNS_ROOT = tmp_path
    try:
        d = evalrun.cmd_run(_A("provider", "cap"))
    finally:
        evalrun.RUNS_ROOT = Path("runs")
    s = json.loads((d / "summary.json").read_text())
    assert prov.hits <= 2  # 300 tokens cannot fund more than two ~100+ token reservations
    assert s["counts"]["end_to_end_failures_included"] > 0  # the cap shows up as failures, loudly


# ------------------------------------------------ generator readiness (wiring only; no model quality)
def test_doctor_reports_blocked_without_a_generator(monkeypatch, capsys):
    monkeypatch.delenv("EVIDENCE_GENERATOR_URL", raising=False)
    with pytest.raises(SystemExit, match="BLOCKED"):
        evalrun.cmd_doctor(None)


def test_doctor_runs_the_canary_against_a_local_endpoint(prov, monkeypatch, capsys):
    monkeypatch.setenv("EVIDENCE_GENERATOR_URL", f"http://127.0.0.1:{prov.server_port}/v1")
    monkeypatch.setenv("EVIDENCE_GENERATOR_MODEL", "m")
    with pytest.raises(SystemExit):  # the stub returns no claims, so the canary must NOT pass
        evalrun.cmd_doctor(None)
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["canary_ok"] is False and out["local"] is True and out["tokens_charged_estimate"] > 0


def test_generated_and_extractive_runs_see_identical_retrieved_evidence(
    prov, monkeypatch, tmp_path
):
    monkeypatch.setenv("EVIDENCE_GENERATOR_URL", f"http://127.0.0.1:{prov.server_port}/v1")
    monkeypatch.setenv("EVIDENCE_GENERATOR_MODEL", "m")
    evalrun.RUNS_ROOT = tmp_path
    try:
        a = evalrun.cmd_run(_A("extractive", "base"))
        import time

        time.sleep(1.1)
        b = evalrun.cmd_run(_A("provider", "gen"))
    finally:
        evalrun.RUNS_ROOT = Path("runs")
    sa, sb = (json.loads((d / "summary.json").read_text()) for d in (a, b))
    assert sa["retrieval_digest"] == sb["retrieval_digest"]
    assert sb["tokens_all_repetitions"]["input"] > 0  # provider usage is counted
    assert sa["tokens_all_repetitions"]["input"] is None  # extractive reports none: unknown, not 0
    # wiring only: this stub always returns zero claims, so the verdict must not be a pass
    r = run_compare(compare._load(a), compare._load(b), CRIT)
    assert r["verdict"] == "fail" and "answer_correctness" in r["reason"]
    # and a different retrieval would be refused
    bad = compare._load(b)
    bad["s"]["retrieval_digest"] = "different"
    assert run_compare(compare._load(a), bad, CRIT)["verdict"] == "insufficient_evidence"


@pytest.mark.parametrize(
    "raw,ok",
    [
        ('{"claims": []}', True),
        ('```json\n{"claims": []}\n```', True),
        ('```\n{"claims": []}\n```', True),
        ('Sure! {"claims": []}', False),  # prose around JSON is not accepted
        ('```json\n{"claims": []}\n``` and more ```', False),
    ],
)
def test_single_markdown_fence_is_tolerated_but_prose_is_not(raw, ok):
    try:
        out = json.loads(generators._unfence(raw))
        assert ok and out == {"claims": []}
    except ValueError:
        assert not ok
