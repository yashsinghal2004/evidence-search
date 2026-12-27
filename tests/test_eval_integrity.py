"""Evaluation-harness integrity: availability across every measured attempt, exact passage ids,
one-sided conflicts, pinned regression corpus, comparable evidence."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from evidence_search.rag import compare, evalrun, generators
from evidence_search.rag.compare import compare as run_compare
from evidence_search.rag.verify import HeuristicSupportVerifier, VerifierUnavailable

CRIT = json.loads(Path("configs/answer_criteria.json").read_text(encoding="utf-8"))
U03 = "does vitamin D prevent fractures"
D01 = "does melatonin shorten sleep onset in adults with insomnia"


class _Args:
    def __init__(self, generator="extractive", tag="t", repeat=3, warmup=1):
        self.generator, self.tag, self.cache = generator, tag, "off"
        self.repeat, self.warmup = repeat, warmup


def _run(tmp_path, monkeypatch, fault=None, **kw):
    """fault(question, call_index) -> None or an exception to raise from the generator."""
    seen: dict[str, int] = {}
    base = generators.ExtractiveGenerator

    class Faulty(base):
        def generate(self, question, pm, budget=None):
            n = seen[question] = seen.get(question, 0) + 1
            exc = fault(question, n) if fault else None
            if exc:
                raise exc
            return super().generate(question, pm, budget)

    monkeypatch.setattr(evalrun.generators, "ExtractiveGenerator", Faulty)
    tmp_path.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(evalrun, "RUNS_ROOT", tmp_path)
    d = evalrun.cmd_run(_Args(**kw))
    return d, json.loads((d / "summary.json").read_text())


def test_denominator_is_every_measured_in_scope_attempt(tmp_path, monkeypatch):
    d, s = _run(tmp_path, monkeypatch)
    assert s["availability"]["attempts"] == 81 and s["availability"]["outages"] == 0
    recs = [json.loads(x) for x in (d / "records.jsonl").read_text().splitlines()]
    assert len(recs) == 29 * 4 and {r["phase"] for r in recs} == {"warmup", "measured"}


def _outage_at(question, call):
    return lambda q, n: (
        generators.GeneratorUnavailable("timeout") if (q, n) == (question, call) else None
    )


def test_one_outage_in_the_middle_repetition_is_rejected_as_1_of_81(tmp_path, monkeypatch):
    # warm-up is call 1; measured repetitions are calls 2, 3, 4: inject at repetition 1 (call 3)
    d_bad, s = _run(tmp_path / "bad", monkeypatch, fault=_outage_at(U03, 3))
    assert s["availability"] == {"attempts": 81, "outages": 1, "outages_by_case": {"u03": 1}}
    assert s["counts"]["end_to_end_failures_included"] == 0  # the quality pass (rep 0) was clean
    clean = compare._load(_run(tmp_path / "clean", monkeypatch)[0])
    r = run_compare(clean, compare._load(d_bad), CRIT)
    assert r["verdict"] == "fail" and "availability" in r["reason"]
    av = next(c for c in r["checks"] if c["check"] == "availability")
    assert av["detail"]["outages"] == 1 and av["detail"]["measured_attempts"] == 81


def test_last_repetition_outage_counts_but_warmup_only_outage_does_not(tmp_path, monkeypatch):
    _, s_last = _run(tmp_path / "last", monkeypatch, fault=_outage_at(U03, 4))
    assert s_last["availability"]["outages"] == 1
    _, s_warm = _run(tmp_path / "warm", monkeypatch, fault=_outage_at(U03, 1))
    assert s_warm["availability"]["outages"] == 0 and s_warm["availability"]["attempts"] == 81


def test_outage_is_distinct_from_abstention_refusal_and_fallback(tmp_path, monkeypatch):
    d, s = _run(tmp_path, monkeypatch, fault=_outage_at(U03, 3))
    recs = [json.loads(x) for x in (d / "records.jsonl").read_text().splitlines()]
    sts = {r["status"] for r in recs if r["id"] == "u03"}
    assert sts == {"insufficient_evidence", "generator_unavailable"}
    assert s["abstention"]["correct_abstentions"] == 8  # rep 0 quality unaffected
    assert "u03" in s["variability"]["questions_with_changing_status"]


def test_verifier_outage_in_the_last_repetition_is_counted(tmp_path, monkeypatch):
    calls = {"n": 0, "cur": None}
    real = evalrun.run_case

    def counting(case, *a, **k):
        calls["cur"] = case["question"]
        if case["question"] == D01:
            calls["n"] += 1
        return real(case, *a, **k)

    class Boom(HeuristicSupportVerifier):
        def verify(self, claim, cited):
            if calls["cur"] == D01 and calls["n"] == 4:
                raise VerifierUnavailable("injected")
            return super().verify(claim, cited)

    monkeypatch.setattr(evalrun, "run_case", counting)
    monkeypatch.setattr(evalrun, "HeuristicSupportVerifier", Boom)
    _, s = _run(tmp_path, monkeypatch)
    assert s["availability"]["outages"] == 1 and s["availability"]["outages_by_case"] == {"d01": 1}


# ------------------------------------------------ passage ids and conflicts in scoring
def _summ(cases, recs):
    return evalrun.summarize(recs, {c["id"]: c for c in cases}, [])


def _case(**kw):
    base = {
        "id": "x",
        "group": "g",
        "expected_status": "answered",
        "answerable": True,
        "reference_facts": ["coffee improved alertness"],
        "supporting_doc_ids": ["a"],
        "contradiction_doc_ids": [],
        "supporting_passage_ids": ["a#p1"],
        "contradicting_passage_ids": [],
    }
    return base | kw


def _rec(status, claims, texts):
    return {
        "id": "x",
        "status": status,
        "claims": claims,
        "claim_texts_for_scoring": texts,
        "timings_ms": {"total": 1.0},
        "retrieved_doc_ids": ["a"],
    }


def test_right_document_wrong_passage_is_not_a_correct_citation():
    cl = lambda pid: [{"doc_ids": ["a"], "passage_ids": [pid], "chars": 10}]  # noqa: E731
    good = _summ([_case()], [_rec("answered", cl("a#p1"), ["Coffee improved alertness."])])
    bad = _summ([_case()], [_rec("answered", cl("a#p0"), ["Coffee improved alertness."])])
    assert good["answer_correctness"]["correct"] == 1
    assert bad["answer_correctness"]["correct"] == 0
    assert bad["passage_level_pairs"]["exact_passage_match"] == 0 and bad["unsupported_pairs"] == 0
    # the document-level count alone would have called this fine: that is why ids are kept


def test_one_sided_conflict_is_not_correct_even_with_the_right_status():
    c = _case(
        expected_status="conflicting_evidence",
        supporting_doc_ids=["a"],
        contradiction_doc_ids=["b"],
        supporting_passage_ids=["a#p0"],
        contradicting_passage_ids=["b#p0"],
    )
    both = [
        {"doc_ids": ["a"], "passage_ids": ["a#p0"], "chars": 5},
        {"doc_ids": ["b"], "passage_ids": ["b#p0"], "chars": 5},
    ]
    one = both[:1]
    t = ["Coffee improved alertness.", "Coffee improved alertness."]
    assert _summ([c], [_rec("conflicting_evidence", both, t)])["answer_correctness"]["correct"] == 1
    assert (
        _summ([c], [_rec("conflicting_evidence", one, t[:1])])["answer_correctness"]["correct"] == 0
    )


def test_exact_passage_ids_survive_the_reviewed_import_into_cases(tmp_path):
    rows = [
        {
            "id": f"s{i}",
            "group": f"g{i}",
            "question": f"q {i}",
            "expected_answerability": "answerable",
            "reference_facts": ["x"],
            "supporting_passage_ids": ["e01#p0"],
            "contradicting_passage_ids": [],
            "provenance": "SYNTHETIC",
            "reviewer_id": "SYNTHETIC-T",
            "review_status": "reviewed",
        }
        for i in range(4)
    ]
    f = tmp_path / "r.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    m = tmp_path / "m.json"
    corpus = "evals/answer/corpus.jsonl"
    evalrun.cmd_import(
        type(
            "A", (), {"file": str(f), "manifest_out": str(m), "allow_small": True, "corpus": corpus}
        )
    )
    man = json.loads(m.read_text())
    split = "heldout" if man["heldout"] else "development"
    _, cases, *_ = evalrun.load_reviewed_inputs(Path(corpus), f, m, split, True)
    assert cases and all(c["supporting_passage_ids"] == ["e01#p0"] for c in cases)


# ------------------------------------------------ regression fixtures use their own corpus
def test_regression_fixtures_run_against_the_pinned_corpus_even_with_a_disjoint_reviewed_corpus(
    tmp_path, monkeypatch
):
    other = tmp_path / "other.jsonl"
    other.write_text(
        json.dumps({"id": "zz1", "title": "t", "text": "Totally different text."}) + "\n"
    )
    reg = evalrun.run_regression(json.loads(Path("evals/answer/regression.json").read_text()))
    assert len(reg) == 15 and all(g.get("executed", True) for g in reg)
    assert not any(g["violations"] for g in reg)


def test_missing_fixture_is_not_a_passed_case(tmp_path):
    cases = [
        {
            "id": "rX",
            "kind": "support",
            "question": "q",
            "doc_ids": ["nope"],
            "expect": "no_claims",
            "claims": [],
        }
    ]
    reg = evalrun.run_regression(cases)
    assert reg[0]["executed"] is False and reg[0]["violations"] == ["fixture_missing"]
    s = evalrun.summarize([], {}, reg)
    assert s["regression"]["cases"] == 0 and s["regression"]["missing_fixtures"] == 1


# ------------------------------------------------ comparable evidence
@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    root = tmp_path_factory.mktemp("runs")
    evalrun.RUNS_ROOT = root
    try:
        a = evalrun.cmd_run(_Args("extractive-v1", "b", 1, 0))
        import time

        time.sleep(1.1)
        b = evalrun.cmd_run(_Args("extractive", "c", 1, 0))
    finally:
        evalrun.RUNS_ROOT = Path("runs")
    return compare._load(a), compare._load(b)


def test_different_ordered_passages_or_scoring_rules_are_inconclusive(pair):
    base, cand = copy.deepcopy(pair[0]), copy.deepcopy(pair[1])
    assert run_compare(base, cand, CRIT)["verdict"] == "pass"
    cand["s"]["evidence_digest"] = "reordered"
    assert run_compare(base, cand, CRIT)["verdict"] == "insufficient_evidence"
    cand = copy.deepcopy(pair[1])
    cand["cfg"]["scoring_version"] = "scoring-1"
    assert run_compare(base, cand, CRIT)["verdict"] == "insufficient_evidence"
    cand = copy.deepcopy(pair[1])
    cand["cfg"]["scope_versions"] = {"scope.json": "changed"}
    assert run_compare(base, cand, CRIT)["verdict"] == "insufficient_evidence"


def test_old_runs_without_attempt_records_are_inconclusive_not_reconstructed():
    old = compare._load(Path("runs/20261226-221921-answer-eval-e4687d5bda72"))
    new = compare._load(sorted(Path("runs").glob("*answer-eval-*"))[-1])
    assert "availability" not in old["s"]
    r = run_compare(new, old, CRIT)
    assert r["verdict"] in ("insufficient_evidence", "fail") and r["verdict"] != "pass"


# ------------------------------------------------ reviewed-data rules (synthetic rows only)
def _row(i, kind="answerable", group=None, sup=("e01#p0",), con=(), **kw):
    r = {
        "id": f"r{i:02d}",
        "group": group or f"g{i}",
        "question": f"synthetic {i}",
        "expected_answerability": kind,
        "reference_facts": ["x"] if sup else [],
        "supporting_passage_ids": list(sup),
        "contradicting_passage_ids": list(con),
        "provenance": "SYNTHETIC",
        "reviewer_id": "SYNTHETIC-T",
        "review_status": "reviewed",
    }
    return r | kw


def _imp(tmp_path, rows):
    f = tmp_path / "r.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    m = tmp_path / "m.json"
    evalrun.cmd_import(
        type(
            "A",
            (),
            {
                "file": str(f),
                "manifest_out": str(m),
                "allow_small": True,
                "corpus": "evals/answer/corpus.jsonl",
            },
        )
    )
    return json.loads(m.read_text())


@pytest.mark.parametrize(
    "row,msg",
    [
        (_row(1, "unanswerable", sup=("e01#p0",)), "empty evidence"),
        (_row(2, "out_of_scope", sup=("e01#p0",)), "empty evidence"),
        (_row(3, "conflicting", sup=("e01#p0",), con=()), "supporting AND contradicting"),
        (_row(4, "answerable", con=("e02#p0",)), "must not list contradicting"),
        (_row(5, disagreement=True), "disagreement needs"),
    ],
)
def test_importer_rejects_evidence_that_contradicts_the_expected_outcome(tmp_path, row, msg):
    with pytest.raises(SystemExit, match=msg):
        _imp(tmp_path, [row])


def test_legitimately_empty_evidence_and_resolved_disagreement_are_accepted(tmp_path):
    rows = [
        _row(1, "unanswerable", sup=()),
        _row(2, "out_of_scope", sup=()),
        _row(3, "conflicting", sup=("e03#p0",), con=("e04#p0",)),
        _row(4, disagreement=True, second_reviewer_id="SYNTHETIC-U", resolution="agreed on e01"),
    ]
    man = _imp(tmp_path, rows)
    assert man["disagreements"] == 1 and man["counts"]["development"] or man["counts"]["heldout"]


def test_questions_sharing_a_group_or_an_evidence_document_stay_on_one_side(tmp_path):
    rows = []
    for i in range(30):  # distinct groups, but pairs share an evidence document
        doc = f"e{(i // 2) % 12 + 1:02d}"
        rows.append(_row(i, group=f"g{i}", sup=(f"{doc}#p0",)))
    rows.append(_row(99, group="g0", sup=("e24#p0",)))  # same group as r00, different evidence
    man = _imp(tmp_path, rows)
    side = {i: "h" for i in man["heldout"]} | {i: "d" for i in man["development"]}
    assert side["r00"] == side["r01"] == side["r99"]  # shared document and shared group
    assert set(man["heldout"]).isdisjoint(man["development"]) and man["counts"]


def test_small_heldout_split_is_not_opened_without_an_explicit_override(tmp_path):
    rows = [_row(i, sup=(f"e{i % 24 + 1:02d}#p0",)) for i in range(8)]
    man = _imp(tmp_path, rows)
    f, m = tmp_path / "r.jsonl", tmp_path / "m.json"
    assert man["min_heldout_to_open"] == 15
    with pytest.raises(SystemExit, match="held-out split has"):
        evalrun.load_reviewed_inputs(Path("evals/answer/corpus.jsonl"), f, m, "heldout")
