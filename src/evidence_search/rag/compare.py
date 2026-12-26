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
    n_a, n_u = s["counts"]["answerable"], s["counts"]["unanswerable"]
    n_lat = s["latency_ms"]["total"]["n"]
    enough = (
        n_a >= ms["answerable_cases"]
        and n_u >= ms["unanswerable_cases"]
        and n_lat >= ms["latency_samples"]
    )
    add(
        "minimum_samples",
        enough,
        {"answerable": n_a, "unanswerable": n_u, "latency_samples": n_lat},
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
    same = (
        all(
            bc.get(k) == cc.get(k)
            for k in (
                "eval_set_version",
                "index_snapshot",
                "retrieval",
                "prompt_version",
                "schema_version",
            )
        )
        or False
    )
    same = same and bc.get("eval_set_version") == cc.get("eval_set_version")
    add(
        "comparable_runs",
        same,
        {
            "eval_set": [bc.get("eval_set_version"), cc.get("eval_set_version")],
            "index": [bc.get("index_snapshot"), cc.get("index_snapshot")],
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
