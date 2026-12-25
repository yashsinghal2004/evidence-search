"""FINAL evaluation on the official SciFact test queries: the ONLY module that reads test qrels.

Guards: needs the frozen selection manifest, EVIDENCE_ALLOW_TEST=1, and refuses a second pass
unless --acknowledge-already-inspected is given (the test set is then no longer clean)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

from . import data, resolve, runs
from .corpus import load_corpus
from .dense import DenseIndex, Encoder, make_spec
from .freeze import MANIFEST
from .metrics import per_query
from .rerank import CrossEncoder, rerank_ids
from .service import Searcher

LOCK = Path("artifacts/final_eval.lock")
BOOT = 10_000


def load_test_qrels() -> dict[str, dict[str, int]]:
    import ir_datasets

    qrels: dict[str, dict[str, int]] = {}
    for r in ir_datasets.load("beir/scifact/test").qrels_iter():
        qrels.setdefault(r.query_id, {})[r.doc_id] = r.relevance
    return qrels


def searcher_for(docs, model, index_dir) -> Searcher:
    enc = Encoder(model)
    return Searcher(docs, DenseIndex.load(Path(index_dir), make_spec(docs, enc)), enc)


def bootstrap_ci(diff: np.ndarray, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(BOOT, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--acknowledge-already-inspected", action="store_true")
    p.add_argument("--g-checkpoint", default=str(resolve.G_CHECKPOINT))
    a = p.parse_args(argv)
    if os.environ.get("EVIDENCE_ALLOW_TEST") != "1":
        print("refusing: set EVIDENCE_ALLOW_TEST=1 to run the one-time final test evaluation")
        return 2
    if not MANIFEST.exists():
        print("refusing: no frozen selection manifest; run `tasks.py freeze` first")
        return 2
    if LOCK.exists() and not a.acknowledge_already_inspected:
        print(
            f"refusing: test set already evaluated ({LOCK.read_text().strip()}). Pass "
            "--acknowledge-already-inspected only if you accept results are no longer clean."
        )
        return 2
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    variants = manifest["final_variants"]

    d = data.DATA_DIR
    docs = load_corpus(d / "corpus.jsonl")
    tq = data._read_jsonl(d / "test_queries.jsonl")
    qrels = load_test_qrels()
    qrels = {q["id"]: qrels[q["id"]] for q in tq if q["id"] in qrels}
    cfg = {
        "split": "TEST (official, 300 queries)",
        "variants": variants,
        "n_judged_queries": len(qrels),
        "bootstrap": {"resamples": BOOT, "seed": 42},
        "manifest_sha256": data.sha256_file(MANIFEST),
        "already_inspected_override": a.acknowledge_already_inspected,
    }
    rd = runs.new_run_dir("final-eval", cfg)

    plan = resolve.variant_plan(manifest, g_checkpoint=Path(a.g_checkpoint))
    unplanned = [v for v in variants if v not in plan]
    if unplanned:
        raise SystemExit(
            f"manifest variants {unplanned} do not match the selected epochs {list(plan)}"
        )
    ranks: dict[str, dict[str, list[str]]] = {}
    texts = {q["id"]: q["text"] for q in tq}
    searchers: dict[tuple, Searcher] = {}
    ces: dict[str | None, CrossEncoder] = {}
    base = Searcher(docs)  # shared BM25 + documents

    def run_mode(s: Searcher, mode: str) -> dict[str, list[str]]:
        return {q["id"]: [r["id"] for r in s.rank(q["text"], mode, 100)[0]] for q in tq}

    for name in variants:  # plan order: first stages precede the rerankers that need them
        spec = plan[name]
        if spec["mode"] != "rerank":
            if spec["encoder"] is None:
                ranks[name] = run_mode(base, "bm25")
            else:
                if spec["encoder"] not in searchers:
                    searchers[spec["encoder"]] = searcher_for(docs, *spec["encoder"])
                ranks[name] = run_mode(searchers[spec["encoder"]], spec["mode"])
    for name in variants:
        spec = plan[name]
        if spec["mode"] == "rerank":
            ce = ces.setdefault(spec["reranker"], CrossEncoder(spec["reranker"]))
            ranks[name] = {}
            for qid, ids in ranks[spec["first"]].items():
                sc = ce.score(texts[qid], [base.docs[x] for x in ids[:20]])
                ranks[name][qid] = rerank_ids(ids, sc, 20)

    pq = {v: per_query(qrels, ranks[v]) for v in variants}
    qids = sorted(qrels)
    ref = np.array([pq["A_bm25"][q]["nDCG@10"] for q in qids])
    summary = {}
    for v in variants:
        arr = np.array([pq[v][q]["nDCG@10"] for q in qids])
        diff = arr - ref
        lo, hi = bootstrap_ci(diff) if v != "A_bm25" else (0.0, 0.0)
        summary[v] = {
            m: float(np.mean([pq[v][q][m] for q in qids]))
            for m in ("nDCG@10", "Recall@10", "MRR@10", "Recall@100")
        }
        summary[v].update(
            {"paired_ndcg10_diff_vs_bm25": float(diff.mean()), "ci95_low": lo, "ci95_high": hi}
        )
    runs.write_json(rd / "metrics.json", summary)
    runs.write_json(rd / "per_query_metrics.json", pq)
    runs.write_json(rd / "rankings.json", ranks)
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    LOCK.write_text(f"{rd.name} (test set inspected)\n")
    print(
        f"{'variant':24}{'nDCG@10':>9}{'R@10':>8}{'MRR@10':>8}{'R@100':>8}{'diff vs BM25 [95% CI]':>34}"
    )
    for v, m in summary.items():
        ci = (
            ""
            if v == "A_bm25"
            else f"{m['paired_ndcg10_diff_vs_bm25']:+.4f} [{m['ci95_low']:+.4f}, {m['ci95_high']:+.4f}]"
        )
        print(
            f"{v:24}{m['nDCG@10']:9.4f}{m['Recall@10']:8.4f}{m['MRR@10']:8.4f}{m['Recall@100']:8.4f}{ci:>34}"
        )
    print("run dir:", rd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
