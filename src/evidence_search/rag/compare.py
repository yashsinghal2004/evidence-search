"""Release comparator: pass / fail / insufficient_evidence between two answer-eval runs.

    python -m evidence_search.rag.compare --baseline RUN --candidate RUN [--criteria FILE]

Rules (configs/answer_criteria.json, fixed before measuring):
  1. incompatible runs (different eval set, index snapshot or retrieval) -> insufficient_evidence
  2. any deterministic safety violation in the candidate -> fail (blocks release)
  3. fewer cases/samples than the minimum -> insufficient_evidence (never a pass)
  4. any metric worse than its tolerance -> fail
  5. otherwise pass. With no baseline the candidate is reported as `initial_baseline`.
Missing quality data is insufficient_evidence, never a pass. Nothing is promoted automatically."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .. import runs

CRITERIA = Path("configs/answer_criteria.json")
RUNS_ROOT = Path("runs")


def _load(d: Path) -> dict:
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    summ = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    return {"cfg": cfg, "s": summ, "dir": str(d)}


def _false_abst(x):
    return _rate(x["abstention"]["false_abstentions"], x["abstention"]["of_answerable"])


def _false_ans(x):
    return _rate(
        x["abstention"]["false_answers_on_unanswerable"], x["abstention"]["of_unanswerable"]
    )


def _rate(num, den):
    return None if not den else num / den


def compare(baseline: dict | None, candidate: dict, criteria: dict) -> dict:
    checks: list[dict] = []
    s = candidate["s"]

    def add(name, ok, detail):
        checks.append({"check": name, "ok": ok, "detail": detail})

    # deterministic safety first: it blocks release regardless of anything else
    bad = {
        k: v
        for k, v in s["regression"]["violations"].items()
        if k in criteria["deterministic_safety"]["must_be_zero"]
    }
    add("deterministic_safety", not bad, bad or "no violations")
    if bad:
        return _result("fail", "deterministic safety violation", checks, baseline, candidate)
    ms = criteria["minimum_samples"]

    def sample_ok(x):
        return (
            x["counts"]["answerable"] >= ms["answerable_cases"]
            and x["counts"]["unanswerable"] >= ms["unanswerable_cases"]
            and x["latency_ms"]["total"]["n"] >= ms["latency_samples"]
        )

    n_a, n_u = s["counts"]["answerable"], s["counts"]["unanswerable"]
    n_lat = s["latency_ms"]["total"]["n"]
    # both sides need enough cases: a rate from a tiny baseline is as noisy as one from a tiny run
    enough = sample_ok(s) and (baseline is None or sample_ok(baseline["s"]))
    add(
        "minimum_samples",
        enough,
        {"answerable": n_a, "unanswerable": n_u, "latency_samples": n_lat},
    )
    n_reg = s["regression"]["cases"]
    reg_ok = (
        s["regression"].get("missing_fixtures", 0) == 0
        and n_reg >= ms.get("regression_cases", 1)
        and (
            baseline is None
            or baseline["s"]["regression"]["cases"] >= ms.get("regression_cases", 1)
        )
    )
    add("regression_executed", reg_ok, {"executed": n_reg, "required": ms.get("regression_cases")})
    if not reg_ok:  # zero executed safety cases is the absence of evidence, never a pass
        return _result(
            "insufficient_evidence", "regression suite not executed", checks, baseline, candidate
        )
    av = s.get("availability")
    if av is None:  # runs from before per-attempt accounting cannot be judged on availability
        add("availability", False, "no per-attempt availability record")
        return _result(
            "insufficient_evidence", "availability not recorded", checks, baseline, candidate
        )
    nscored, fails = av["attempts"], av["outages"]
    budget = criteria.get("failure_budget", {}).get("max_end_to_end_failure_rate", 0.0)
    rate = fails / nscored if nscored else None
    add(
        "availability",
        rate is not None and rate <= budget + 1e-12,
        {
            "outages": fails,
            "measured_attempts": nscored,
            "budget": budget,
            "by_case": av["outages_by_case"],
        },
    )
    if rate is None or rate > budget + 1e-12:
        return _result(
            "fail",
            "availability: outages exceed the failure budget (an outage is not an abstention)",
            checks,
            baseline,
            candidate,
        )
    if (
        s["answer_correctness"]["rate"] is None
        or s["claim_citation_pairs"]["rate"] is None
        and s["answer_rate"]["answered"]
    ):
        add("quality_data_present", False, "answer correctness or citation support missing")
        return _result("insufficient_evidence", "missing quality data", checks, baseline, candidate)
    if baseline is None:
        return _result(
            "initial_baseline",
            "no earlier comparable run; this run becomes the baseline",
            checks,
            baseline,
            candidate,
        )
    bc, cc = baseline["cfg"], candidate["cfg"]
    bs = baseline["s"]

    def same_set():
        if bc.get("canonicalization") and cc.get("canonicalization"):
            return bc.get("eval_set_version") == cc.get("eval_set_version")
        # an older manifest recorded the raw bytes on disk (line-ending dependent): accept it when
        # it equals either form of the candidate's digest, and say so
        return bc.get("eval_set_version") in (
            cc.get("eval_set_version"),
            cc.get("eval_set_raw_version"),
        )

    # the prompt belongs to the candidate generator (an extractive baseline has none), so it is
    # recorded but not required to match; evidence, schema, scoring and suites are
    keys = ("index_snapshot", "retrieval", "schema_version")
    same = same_set() and all(bc.get(k) == cc.get(k) for k in keys)
    same = same and bc.get("regression_version") in (
        cc.get("regression_version"),
        cc.get("regression_raw_digest"),
    )
    rd_b, rd_c = bs.get("retrieval_digest"), s.get("retrieval_digest")
    ev_b, ev_c = bs.get("evidence_digest"), s.get("evidence_digest")
    same = same and ev_b is not None and ev_b == ev_c  # same ordered passages sent to the answerer
    same = same and bc.get("scoring_version") == cc.get("scoring_version") is not None
    same = same and bc.get("scope_versions") == cc.get("scope_versions")
    ids_b, ids_c = bs.get("case_id_digest"), s.get("case_id_digest")
    # both generators must have been shown the SAME retrieved documents for every case
    same = same and (rd_b is None or rd_b == rd_c)
    same = same and (ids_b is None or ids_b == ids_c)
    same = same and set(bs.get("regression_case_ids") or []) <= set(
        s.get("regression_case_ids") or []
    )
    add(
        "comparable_runs",
        same,
        {
            "eval_set": [bc.get("eval_set_version"), cc.get("eval_set_version")],
            "index": [bc.get("index_snapshot"), cc.get("index_snapshot")],
            "case_ids": [ids_b, ids_c],
            "retrieved_evidence": [rd_b, rd_c],
            "ordered_passages": [ev_b, ev_c],
            "scoring": [bc.get("scoring_version"), cc.get("scoring_version")],
            "regression": [bc.get("regression_version"), cc.get("regression_version")],
        },
    )
    if not same:
        return _result("insufficient_evidence", "incompatible runs", checks, baseline, candidate)
    if not enough:
        return _result(
            "insufficient_evidence", "below minimum sample size", checks, baseline, candidate
        )
    b = baseline["s"]
    tol = criteria["tolerances"]

    def drop(name, bv, cv, limit, higher_is_better=True):
        if bv is None or cv is None:
            add(name, False, "value missing")
            return
        delta = (bv - cv) if higher_is_better else (cv - bv)
        add(
            name,
            delta <= limit + 1e-12,
            {"baseline": round(bv, 4), "candidate": round(cv, 4), "allowed_worsening": limit},
        )

    drop(
        "answer_correctness",
        b["answer_correctness"]["rate"],
        s["answer_correctness"]["rate"],
        tol["answer_correctness_drop_abs"],
    )
    drop(
        "citation_support",
        b["claim_citation_pairs"]["rate"],
        s["claim_citation_pairs"]["rate"],
        tol["citation_support_drop_abs"],
    )
    ba, ca = b["abstention"], s["abstention"]
    drop(
        "correct_abstention",
        _rate(ba["correct_abstentions"], ba["of_unanswerable"]),
        _rate(ca["correct_abstentions"], ca["of_unanswerable"]),
        tol.get("correct_abstention_drop_abs", 0.0),
    )
    fs_b = b["regression"].get("false_suppressions", 0)
    fs_c = s["regression"].get("false_suppressions", 0)
    add(
        "false_suppression",
        fs_c - fs_b <= tol.get("false_suppression_increase_abs", 0),
        {"baseline": fs_b, "candidate": fs_c},
    )
    gate = criteria.get("scope_gate", {})
    sc, sb = s.get("scope_suite"), b.get("scope_suite")
    if sc is not None and gate:
        add(
            "scope_gate",
            sc["unnecessary_refusals"] <= gate["max_unnecessary_refusals"]
            and len(sc["missed_declines"])
            <= max(gate["max_missed_declines"], len(sb["missed_declines"]) if sb else 0),
            {
                "missed_declines": sc["missed_declines"],
                "unnecessary_refusals": sc["unnecessary_refusals"],
                "baseline_missed": sb["missed_declines"] if sb else None,
            },
        )
        u, ub = s.get("scope_suite_unseen"), b.get("scope_suite_unseen")
        if u is not None and ub is not None:
            add(
                "scope_gate_rephrased",
                len(u["missed_declines"]) <= len(ub["missed_declines"])
                and u["unnecessary_refusals"] <= ub["unnecessary_refusals"],
                {
                    "missed": [len(ub["missed_declines"]), len(u["missed_declines"])],
                    "refusals": [ub["unnecessary_refusals"], u["unnecessary_refusals"]],
                },
            )
    elif gate:
        add("scope_gate", False, "scope suite results missing")
    drop(
        "false_abstention",
        _false_abst(b),
        _false_abst(s),
        tol["false_abstention_increase_abs"],
        higher_is_better=False,
    )
    drop(
        "false_answer",
        _false_ans(b),
        _false_ans(s),
        tol["false_answer_increase_abs"],
        higher_is_better=False,
    )
    bp, cp = b["latency_ms"]["total"]["p95"], s["latency_ms"]["total"]["p95"]
    lat_ok = cp <= bp * tol["p95_latency_ratio_max"] or (cp - bp) <= tol["p95_latency_abs_floor_ms"]
    add(
        "p95_total_latency",
        lat_ok,
        {
            "baseline_ms": round(bp, 3),
            "candidate_ms": round(cp, 3),
            "ratio_max": tol["p95_latency_ratio_max"],
            "abs_floor_ms": tol["p95_latency_abs_floor_ms"],
        },
    )
    if (
        b.get("cost_usd") is not None
        and s.get("cost_usd") is not None
        and tol["cost_increase_ratio_max"] is not None
    ):
        add(
            "cost",
            s["cost_usd"] <= b["cost_usd"] * tol["cost_increase_ratio_max"],
            {"baseline": b["cost_usd"], "candidate": s["cost_usd"]},
        )
    else:
        add("cost", True, "not measured (no priced provider); not counted")
    failed = [c["check"] for c in checks if not c["ok"]]
    return _result(
        "fail" if failed else "pass",
        ("regression in: " + ", ".join(failed)) if failed else "all checks within tolerance",
        checks,
        baseline,
        candidate,
    )


def _result(verdict, why, checks, baseline, candidate) -> dict:
    return {
        "verdict": verdict,
        "reason": why,
        "baseline": baseline["dir"] if baseline else None,
        "candidate": candidate["dir"],
        "checks": checks,
        "evidence_level": (candidate["cfg"].get("eval_set") or "unknown").split(" ")[0],
        "evidence_note": "development-set evidence: not a held-out result and not human-reviewed"
        if str(candidate["cfg"].get("eval_set", "")).startswith("development")
        else "",
        "authorizes_quality_claim": verdict == "pass"
        and str(candidate["cfg"].get("eval_set", "")).startswith("reviewed heldout"),
    }


def render(res: dict) -> str:
    L = [
        f"# Answer release comparison: **{res['verdict']}**",
        "",
        f"Reason: {res['reason']}.",
        "",
        f"Baseline: `{res['baseline']}`  ",
        f"Candidate: `{res['candidate']}`",
        "",
        "| Check | OK | Detail |",
        "|---|---|---|",
    ]
    L += [
        f"| {c['check']} | {'yes' if c['ok'] else 'NO'} | `{json.dumps(c['detail'])}` |"
        for c in res["checks"]
    ]
    L += [
        "",
        "Only `pass` allows a release candidate to proceed; `insufficient_evidence` is not a pass.",
    ]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline")
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--criteria", default=str(CRITERIA))
    ap.add_argument("--save", action="store_true", help="write a new runs/ record")
    a = ap.parse_args(argv)
    crit = json.loads(Path(a.criteria).read_text(encoding="utf-8"))
    res = compare(_load(Path(a.baseline)) if a.baseline else None, _load(Path(a.candidate)), crit)
    print(render(res))
    if a.save:
        d = runs.new_run_dir(
            "answer-compare",
            {"baseline": a.baseline, "candidate": a.candidate, "criteria": crit["version"]},
        )
        runs.write_json(d / "result.json", res)
        (d / "report.md").write_text(render(res), encoding="utf-8")
        print(d)
    return 0 if res["verdict"] in ("pass", "initial_baseline") else 1


if __name__ == "__main__":
    raise SystemExit(main())
