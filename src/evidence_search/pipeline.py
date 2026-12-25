"""index and eval-dev commands (development only: train + validation, never test labels)."""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

from . import data, runs
from .corpus import load_corpus, load_qrels
from .dense import DEFAULT_MODEL, DenseIndex, Encoder, build_index, make_spec
from .metrics import evaluate, per_query
from .service import Searcher
from .split import load_split

INDEX_DIR = Path("artifacts/index/minilm-base")
DEPTH = 100


def load_searcher(
    model: str = DEFAULT_MODEL, index_dir: Path = INDEX_DIR, with_dense: bool = True
) -> Searcher:
    docs = load_corpus(data.DATA_DIR / "corpus.jsonl")
    if not with_dense:
        return Searcher(docs)
    enc = Encoder(model)
    return Searcher(docs, DenseIndex.load(index_dir, make_spec(docs, enc)), enc)


def cmd_index(a) -> int:
    docs = load_corpus(data.DATA_DIR / "corpus.jsonl")
    enc = Encoder(a.model)
    t = time.perf_counter()
    m = build_index(docs, enc, Path(a.index_dir), batch_size=a.batch_size, overwrite=a.overwrite)
    print(
        f"indexed {m['n_docs']} docs dim={m['dim']} truncated={m['truncated_fraction']:.3%} "
        f"rev={m['spec']['model_revision'][:10]} in {time.perf_counter() - t:.0f}s -> {a.index_dir}"
    )
    return 0


def dev_data():
    d = data.DATA_DIR
    split = load_split(d)
    val = set(split["val_ids"])
    queries = [q for q in data._read_jsonl(d / "train_queries.jsonl") if q["id"] in val]
    qrels = {q: m for q, m in load_qrels(d / "train_qrels.tsv").items() if q in val}
    return queries, qrels


def cmd_eval_dev(a) -> int:
    queries, qrels = dev_data()
    s = load_searcher(a.model, Path(a.index_dir))
    modes = a.modes.split(",")
    cfg = {
        "split": "validation",
        "n_queries": len(queries),
        "modes": modes,
        "depth": DEPTH,
        "model": a.model,
        "index_manifest": s.dense.manifest,
        "bm25": {"k1": 1.2, "b": 0.75},
        "rrf_k": 60,
        "seed": 42,
    }
    rd = runs.new_run_dir("eval-dev", cfg)
    s.rank("warmup query", "hybrid", 10)  # exclude one-time costs from timings
    result, rankings, latencies, pqs = {}, {}, {}, {}
    for mode in modes:
        run, lat = {}, {}
        for q in queries:
            t = time.perf_counter()
            rows, tim = s.rank(q["text"], mode, DEPTH)
            tim["total"] = (time.perf_counter() - t) * 1000
            run[q["id"]] = [r["id"] for r in rows]
            lat[q["id"]] = tim
        rankings[mode], latencies[mode] = run, lat
        pqs[mode] = per_query(qrels, run)
        tot = sorted(v["total"] for v in lat.values())
        result[mode] = {
            **evaluate(qrels, run),
            "latency_ms_mean": statistics.mean(tot),
            "latency_ms_p50": tot[len(tot) // 2],
            "latency_ms_p95": tot[int(0.95 * len(tot)) - 1],
            "empty_rankings": sum(1 for v in run.values() if not v),
        }
    runs.write_json(rd / "metrics.json", result)
    runs.write_json(rd / "per_query_metrics.json", pqs)
    runs.write_json(rd / "rankings.json", rankings)
    runs.write_json(rd / "latencies.json", latencies)
    _analysis(rd, queries, qrels, rankings, pqs, s)
    print(f"{'mode':8}{'nDCG@10':>9}{'R@10':>8}{'MRR@10':>8}{'R@100':>8}{'p50ms':>8}{'p95ms':>8}")
    for m, r in result.items():
        print(
            f"{m:8}{r['nDCG@10']:9.4f}{r['Recall@10']:8.4f}{r['MRR@10']:8.4f}"
            f"{r['Recall@100']:8.4f}{r['latency_ms_p50']:8.1f}{r['latency_ms_p95']:8.1f}"
        )
    print("run dir:", rd)
    return 0


def _analysis(rd, queries, qrels, rankings, pqs, s) -> None:
    """Wins/failures per method and whether truncation explains misses."""
    text = {q["id"]: q["text"] for q in queries}
    out: dict = {"examples": {}}
    if {"bm25", "dense"} <= set(pqs):
        diffs = {q: pqs["dense"][q]["nDCG@10"] - pqs["bm25"][q]["nDCG@10"] for q in pqs["bm25"]}
        by = sorted(diffs, key=diffs.get)
        out["examples"]["bm25_wins"] = [
            {
                "qid": q,
                "query": text[q],
                "delta_dense_minus_bm25": diffs[q],
                "relevant": list(qrels[q]),
                "bm25_top3": rankings["bm25"][q][:3],
                "dense_top3": rankings["dense"][q][:3],
            }
            for q in by[:5]
        ]
        out["examples"]["dense_wins"] = [
            {
                "qid": q,
                "query": text[q],
                "delta_dense_minus_bm25": diffs[q],
                "relevant": list(qrels[q]),
                "bm25_top3": rankings["bm25"][q][:3],
                "dense_top3": rankings["dense"][q][:3],
            }
            for q in by[::-1][:5]
        ]
    if "dense" in pqs and s.dense:
        enc = s.encoder
        trunc = {
            d: len(enc.model.tokenizer(s.docs[d].full_text)["input_ids"]) > enc.max_seq_length
            for q in qrels
            for d in qrels[q]
        }
        tq = [q for q in qrels if any(trunc[d] for d in qrels[q])]
        ok = [q for q in qrels if q not in set(tq)]
        mean = lambda qs, m: statistics.mean(pqs[m][q]["nDCG@10"] for q in qs) if qs else None  # noqa: E731
        out["truncation"] = {
            "queries_with_truncated_positive": len(tq),
            "queries_without": len(ok),
            **{f"{m}_ndcg_truncated": mean(tq, m) for m in pqs},
            **{f"{m}_ndcg_not_truncated": mean(ok, m) for m in pqs},
        }
    runs.write_json(rd / "analysis.json", out)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["index", "eval-dev"])
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--index-dir", default=str(INDEX_DIR))
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--overwrite", action="store_true", help="replace an existing index")
    p.add_argument("--modes", default="bm25,dense,hybrid")
    a = p.parse_args(argv)
    return {"index": cmd_index, "eval-dev": cmd_eval_dev}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
