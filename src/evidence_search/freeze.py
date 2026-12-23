"""Apply the PRE-REGISTERED selection rule (docs/experiment_plan.md) to VALIDATION numbers and
write a read-only selection manifest. No test labels are read here."""

from __future__ import annotations

import argparse
import json
import os
import stat
import statistics
import sys
from pathlib import Path

from . import data, runs
from .data import sha256_file

TOLERANCE = 0.01
P95_BUDGET_MS = 500.0
MAX_FAIL_RATE = 0.01
MANIFEST = Path("artifacts/serving/selection_manifest.json")
SELECTION = Path("artifacts/serving/selection.json")

# Frozen list of variants that the final evaluator will score (decided BEFORE any test labels).
FINAL_VARIANTS = [
    "A_bm25",
    "B_dense_base",
    "C_hybrid_base",
    "D0_dense_e1",
    "D1_dense_e1",
    "E_hybrid_D1e1",
    "F_rerank20_on_E",
    "F_rerank20_on_bm25",
]


def _load(p) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    for k in ("eval-dev", "train-D0", "train-D1", "rerank-E", "rerank-bm25", "loadtest"):
        p.add_argument(f"--{k}", default=None, help="run dir (default: newest matching)")
    p.add_argument("--include-G", default=None, help="train-reranker-G run dir if it ran")
    a = p.parse_args(argv)
    a.eval_dev = a.eval_dev or runs.find_run("eval-dev", lambda c: "hybrid" in c["modes"])
    a.train_D0 = a.train_D0 or runs.find_run("train-D0")
    a.train_D1 = a.train_D1 or runs.find_run("train-D1")
    a.rerank_E = a.rerank_E or runs.find_run("rerank-dev", lambda c: c["first_stage"] == "hybrid")
    a.rerank_bm25 = a.rerank_bm25 or runs.find_run(
        "rerank-dev", lambda c: c["first_stage"] == "bm25"
    )
    a.loadtest = a.loadtest or runs.find_run("loadtest-run")

    base = _load(Path(a.eval_dev) / "metrics.json")
    d0 = _load(Path(a.train_D0) / "epoch_metrics.json")
    d1 = _load(Path(a.train_D1) / "epoch_metrics.json")
    rE = _load(Path(a.rerank_E) / "metrics.json")
    rB = _load(Path(a.rerank_bm25) / "metrics.json")
    lt = _load(Path(a.loadtest) / "summary.json")

    q = {  # validation nDCG@10 per candidate
        "bm25": base["bm25"]["nDCG@10"],
        "hybrid_E": max(d1, key=lambda m: m["dense"]["nDCG@10"])["E_hybrid"]["nDCG@10"],
        "rerank_E_d20": rE["rerank@20"]["nDCG@10"],
    }
    served = {}
    for name, v in lt.items():
        c1 = [r for k, r in v["runs"].items() if k.startswith("c1_")]
        n = sum(r["n_total"] for r in c1)
        fails = sum(r["non_2xx"] + r["fallbacks"] for r in c1)
        served[name] = {
            "p95_ms_c1_median_of_runs": statistics.median(r["p95_ms"] for r in c1),
            "fail_or_fallback_rate": fails / max(1, n),
            "n_requests": n,
        }
    rows = []
    for name, ndcg in q.items():
        s = served[name]
        eligible = (
            s["p95_ms_c1_median_of_runs"] < P95_BUDGET_MS
            and s["fail_or_fallback_rate"] < MAX_FAIL_RATE
        )
        rows.append({"system": name, "val_ndcg10": ndcg, **s, "eligible": eligible})
    elig = [r for r in rows if r["eligible"]]
    if elig:
        best = max(r["val_ndcg10"] for r in elig)
        near = [r for r in elig if best - r["val_ndcg10"] <= TOLERANCE]
        chosen = min(near, key=lambda r: r["p95_ms_c1_median_of_runs"])
        rationale = (
            f"fastest eligible system within {TOLERANCE} nDCG@10 of the best eligible "
            f"({best:.4f}); chosen {chosen['system']}"
        )
    else:
        chosen = None
        rationale = "no system met the latency/failure budget; BM25 kept as the fast default"

    auto = (chosen or {"system": "bm25"})["system"]
    auto_mode = {"bm25": "bm25", "hybrid_E": "hybrid", "rerank_E_d20": "rerank"}[auto]
    manifest = {
        "rule": {
            "tolerance_abs_ndcg10": TOLERANCE,
            "p95_budget_ms": P95_BUDGET_MS,
            "max_fail_rate": MAX_FAIL_RATE,
            "primary_comparison": "chosen vs A_bm25",
        },
        "candidates": rows,
        "informational_not_served": {
            "rerank_on_bm25_d20_val_ndcg10": rB["rerank@20"]["nDCG@10"],
            "rerank_E_d50_val_ndcg10": rE["rerank@50"]["nDCG@10"],
        },
        "selected": auto,
        "auto_mode": auto_mode,
        "rationale": rationale,
        "final_variants": FINAL_VARIANTS + (["G_reranker_ft"] if a.include_G else []),
        "validation_only": True,
        "sources": {k: str(v) for k, v in vars(a).items() if v},
        "retriever_selected": {
            "D0": max(d0, key=lambda m: m["dense"]["nDCG@10"])["epoch"],
            "D1": max(d1, key=lambda m: m["dense"]["nDCG@10"])["epoch"],
            "D1_epochs_evaluated": [m["epoch"] for m in d1],
            "D1_note": "epoch 3 not run (process interrupted at step 98/147)",
        },
        "fingerprints": {
            "data_manifest_sha256": sha256_file(data.DATA_DIR / "manifest.json"),
            "split_sha256": sha256_file(data.DATA_DIR / "split.json"),
            "index_E_manifest": _load("artifacts/index/D1-seed42-e1/manifest.json")["spec"],
            "index_base_manifest": _load("artifacts/index/minilm-base/manifest.json")["spec"],
            "cross_encoder_revision": Path("models/ms-marco-MiniLM-L6-v2/REVISION").read_text(),
            "environment": runs.environment(),
        },
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    if MANIFEST.exists():
        os.chmod(MANIFEST, stat.S_IWRITE)
    MANIFEST.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    os.chmod(MANIFEST, stat.S_IREAD)
    SELECTION.write_text(
        json.dumps(
            {"auto_mode": auto_mode, "validated": True, "manifest_sha256": sha256_file(MANIFEST)}
        ),
        encoding="utf-8",
    )
    for r in rows:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print("SELECTED:", auto, "|", rationale)
    return 0


if __name__ == "__main__":
    sys.exit(main())
