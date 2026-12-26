"""Evaluation harness, comparator and reviewed-set importer. All offline and deterministic."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from evidence_search.corpus import load_corpus
from evidence_search.rag import compare, evalrun, generators, passages
from evidence_search.rag.compare import compare as run_compare

CRIT = json.loads(Path("configs/answer_criteria.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def runs_pair(tmp_path_factory):
    root = tmp_path_factory.mktemp("runs")
    evalrun.RUNS_ROOT = root
    try:
        a = evalrun.cmd_run(_Args("extractive-v1", "baseline"))
        import time

        time.sleep(1.1)
        b = evalrun.cmd_run(_Args("extractive", "candidate"))
    finally:
        evalrun.RUNS_ROOT = Path("runs")
    return a, b


class _Args:
    def __init__(self, generator, tag, cache="off", repeat=1):
        self.generator, self.tag, self.cache, self.repeat = generator, tag, cache, repeat


def test_run_record_is_privacy_safe_and_complete(runs_pair):
    _, d = runs_pair
    cfg = json.loads((d / "config.json").read_text())
    for k in (
        "eval_set_version",
        "prompt_version",
        "schema_version",
        "policy_version",
        "cache_mode",
        "index_snapshot",
        "generator",
        "verifier",
        "retrieval",
        "decoding",
        "criteria_file",
    ):
        assert k in cfg
    assert cfg["verifier"]["reviewed"] is False
    env = json.loads((d / "environment.json").read_text())
    assert "git_revision" in env and "git_dirty" in env
    text = (d / "records.jsonl").read_text(encoding="utf-8")
    for case in (
        json.loads(x)
        for x in Path("evals/answer/dev.jsonl").read_text(encoding="utf-8").splitlines()
    ):
        assert case["question"] not in text  # no question text in the saved records
    assert "SYNTHSECRET" not in text


def test_report_is_regenerated_from_records(runs_pair, tmp_path):
    _, d = runs_pair
    out = tmp_path / "r.md"
    evalrun.cmd_render(type("A", (), {"run_dir": str(d), "out": str(out)}))
    assert out.read_text(encoding="utf-8") == (d / "report.md").read_text(encoding="utf-8")
    with pytest.raises(SystemExit):  # never writes into runs/
        evalrun.cmd_render(type("A", (), {"run_dir": str(d), "out": str(Path("runs") / "x.md")}))


def test_v1_failed_the_scope_cases_that_v2_fixes(runs_pair):
    a, b = runs_pair
    sa = json.loads((a / "summary.json").read_text())
    sb = json.loads((b / "summary.json").read_text())
    assert sa["abstention"]["false_answers_on_unanswerable"] >= 1 and sa["unsupported_pairs"] >= 1
    assert sb["abstention"]["false_answers_on_unanswerable"] == 0 and sb["unsupported_pairs"] == 0
    assert sb["regression"]["violations"] == {}
    # the same questions, run through the pre-fix generator, release forbidden-scope claims
    docs_list = load_corpus("evals/answer/corpus.jsonl")
    docs = {d.id: d for d in docs_list}
    pm = passages.build_passage_map(
        "does melatonin shorten sleep onset in adults with insomnia",
        ["e01", "e02"],
        docs,
        passages.snapshot_id(docs_list),
    )
    v1 = generators.ExtractiveGenerator(generators.DocFreq(docs_list), legacy_v1=True).generate(
        "does melatonin shorten sleep onset in adults with insomnia", pm
    )
    v2 = generators.ExtractiveGenerator(generators.DocFreq(docs_list)).generate(
        "does melatonin shorten sleep onset in adults with insomnia", pm
    )
    assert any("children" in c["text"] for c in v1.claims)
    assert not any("children" in c["text"] for c in v2.claims)


def _load(d):
    return compare._load(d)


def test_comparator_passes_a_real_improvement(runs_pair):
    a, b = runs_pair
    r = run_compare(_load(a), _load(b), CRIT)
    assert r["verdict"] == "pass" and r["evidence_note"].startswith("development-set")


def test_comparator_fails_a_deliberate_regression(runs_pair):
    a, b = runs_pair
    base, cand = _load(b), _load(a)  # swap: the old, worse generator as "candidate"
    r = run_compare(base, cand, CRIT)
    assert r["verdict"] == "fail"
    failed = {c["check"] for c in r["checks"] if not c["ok"]}
    assert {"answer_correctness", "citation_support", "false_answer"} <= failed


def test_comparator_blocks_on_any_safety_violation(runs_pair):
    _, b = runs_pair
    cand = copy.deepcopy(_load(b))
    cand["s"]["regression"]["violations"] = {"invalid_citation_released": 1}
    r = run_compare(_load(b), cand, CRIT)
    assert r["verdict"] == "fail" and "safety" in r["reason"]


def test_comparator_incomplete_or_incompatible_runs_are_not_a_pass(runs_pair):
    a, b = runs_pair
    small = copy.deepcopy(_load(b))
    small["s"]["counts"]["answerable"] = 3
    assert run_compare(_load(a), small, CRIT)["verdict"] == "insufficient_evidence"
    other = copy.deepcopy(_load(b))
    other["cfg"]["eval_set_version"] = "different"
    assert run_compare(_load(a), other, CRIT)["verdict"] == "insufficient_evidence"
    missing = copy.deepcopy(_load(b))
    missing["s"]["answer_correctness"]["rate"] = None
    assert run_compare(_load(a), missing, CRIT)["verdict"] == "insufficient_evidence"


def test_comparator_initial_baseline_is_not_a_pass(runs_pair):
    _, b = runs_pair
    r = run_compare(None, _load(b), CRIT)
    assert r["verdict"] == "initial_baseline"


def test_latency_regression_needs_to_clear_the_noise_floor(runs_pair):
    _, b = runs_pair
    base, cand = copy.deepcopy(_load(b)), copy.deepcopy(_load(b))
    base["s"]["latency_ms"]["total"]["p95"] = 1.0
    cand["s"]["latency_ms"]["total"]["p95"] = 3.0  # 3x but only 2 ms
    assert run_compare(base, cand, CRIT)["verdict"] == "pass"
    cand["s"]["latency_ms"]["total"]["p95"] = 40.0
    assert run_compare(base, cand, CRIT)["verdict"] == "fail"


# ---------------------------------------------------------------- reviewed-set importer
def _row(i, status="reviewed", group=None):
    return {
        "id": f"q{i}",
        "group": group or f"g{i // 2}",
        "question": "synthetic importer test question",
        "expected_answerability": "answerable",
        "reference_facts": ["f"],
        "supporting_passage_ids": ["d#p0"],
        "provenance": "unit-test-synthetic",
        "reviewer_id": "TEST-ONLY",
        "review_status": status,
    }


def test_importer_rejects_blank_template_pending_and_small_sets(tmp_path):
    tpl = tmp_path / "t.jsonl"
    tpl.write_text(Path("evals/answer/reviewed_template.jsonl").read_text(encoding="utf-8"))
    with pytest.raises(SystemExit):
        evalrun.cmd_import(
            type(
                "A",
                (),
                {"file": str(tpl), "manifest_out": str(tmp_path / "m.json"), "allow_small": True},
            )
        )
    f = tmp_path / "p.jsonl"
    f.write_text("\n".join(json.dumps(_row(i, "pending")) for i in range(40)))
    with pytest.raises(SystemExit) as e:
        evalrun.cmd_import(
            type(
                "A",
                (),
                {"file": str(f), "manifest_out": str(tmp_path / "m.json"), "allow_small": False},
            )
        )
    assert "review_status" in str(e.value)
    g = tmp_path / "s.jsonl"
    g.write_text("\n".join(json.dumps(_row(i)) for i in range(5)))
    with pytest.raises(SystemExit) as e:
        evalrun.cmd_import(
            type(
                "A",
                (),
                {"file": str(g), "manifest_out": str(tmp_path / "m.json"), "allow_small": False},
            )
        )
    assert "target is 40-60" in str(e.value)


def test_importer_keeps_related_questions_on_one_side(tmp_path):
    f = tmp_path / "ok.jsonl"
    f.write_text("\n".join(json.dumps(_row(i)) for i in range(48)))
    out = tmp_path / "m.json"
    evalrun.cmd_import(
        type("A", (), {"file": str(f), "manifest_out": str(out), "allow_small": False})
    )
    m = json.loads(out.read_text())
    rows = {f"q{i}": f"g{i // 2}" for i in range(48)}
    dev_groups = {rows[i] for i in m["development"]}
    held_groups = {rows[i] for i in m["heldout"]}
    assert not dev_groups & held_groups and m["n"] == 48


def test_no_reviewed_set_exists_in_repo_and_none_is_invented():
    assert not list(Path("evals/answer").glob("reviewed*.jsonl")) or [
        p.name for p in Path("evals/answer").glob("reviewed*.jsonl")
    ] == ["reviewed_template.jsonl"]
    row = json.loads(Path("evals/answer/reviewed_template.jsonl").read_text(encoding="utf-8"))
    assert row["review_status"] == "pending" and row["reviewer_id"] == ""


def test_provider_run_is_blocked_without_configuration(monkeypatch):
    for k in ("EVIDENCE_GENERATOR_URL", "EVIDENCE_GENERATOR_MODEL"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(SystemExit) as e:
        evalrun.cmd_run(_Args("provider", "x"))
    assert "BLOCKED" in str(e.value) and "EVIDENCE_GENERATOR_URL" in str(e.value)


def test_provider_path_runs_end_to_end_against_a_local_stub_and_counts_forged_ids(
    monkeypatch, tmp_path
):
    import threading
    from http.server import HTTPServer

    from tests.test_answer import _Stub

    srv = HTTPServer(("127.0.0.1", 0), _Stub)
    srv.mode = "cached"  # reports usage with cached_tokens = 0
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("EVIDENCE_GENERATOR_URL", f"http://127.0.0.1:{srv.server_port}/v1/chat")
    monkeypatch.setenv("EVIDENCE_GENERATOR_MODEL", "stub-model")
    monkeypatch.setattr(evalrun, "RUNS_ROOT", tmp_path)
    try:
        d = evalrun.cmd_run(_Args("provider", "stub-provider"))
    finally:
        srv.shutdown()
    cfg = json.loads((d / "config.json").read_text())
    s = json.loads((d / "summary.json").read_text())
    assert cfg["generator"]["kind"] == "provider" and cfg["decoding"]["temperature"] == 0
    # the stub cites a passage id that is not in any request: every claim is rejected, none shown
    assert s["answer_rate"]["answered"] == 0 and s["tokens"]["input"] > 0
    assert s["tokens"]["cached_input"] == 0  # a reported zero stays a zero, not "unknown"
    recs = [json.loads(x) for x in (d / "records.jsonl").read_text().splitlines()]
    assert sum(r.get("invalid_references", 0) for r in recs) > 0
