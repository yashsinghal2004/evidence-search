"""Does LLM multi-query retrieval beat plain BM25? Measured on the SciFact VALIDATION split only.

For each validation query the configured local LLM writes up to n paraphrases; each paraphrase and
the original are ranked by BM25 and fused with reciprocal rank fusion (the production path in
api.py). Reported against BM25 on the same queries with the repository's own metrics. Validation
queries only: no test labels are read.

    EVIDENCE_GENERATOR_URL=... EVIDENCE_GENERATOR_MODEL=... \\
        python -m evidence_search.rag.query_eval [--n 2] [--limit 0] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from ..metrics import evaluate, per_query
from ..pipeline import dev_data, load_searcher
from . import generators, query

DEPTH = 100


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="first N validation queries (0 = all)")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    provider = generators.ProviderGenerator.from_env()
    rewriter = query.ProviderRewriter.from_provider(provider)
    if rewriter is None:
        raise SystemExit("BLOCKED: set EVIDENCE_GENERATOR_URL and EVIDENCE_GENERATOR_MODEL")
    rewriter.timeout_s = 60.0
    queries, qrels = dev_data()
    if a.limit:
        queries = queries[: a.limit]
    s = load_searcher(with_dense=False)
    base, multi, n_var, secs = {}, {}, [], []
    for q in queries:
        text = q["text"]
        rank0 = [r["id"] for r in s.rank(text, "bm25", DEPTH)[0]]
        t = time.perf_counter()
        extra = query.variants(text, rewriter, a.n)
        secs.append(time.perf_counter() - t)
        n_var.append(len(extra))
        rankings = [rank0] + [[r["id"] for r in s.rank(v, "bm25", DEPTH)[0]] for v in extra]
        base[q["id"]] = rank0
        multi[q["id"]] = query.fuse_rankings(rankings, DEPTH)
    qr = {k: v for k, v in qrels.items() if k in base}
    pb, pm = per_query(qr, base), per_query(qr, multi)
    diffs = [pm[k]["nDCG@10"] - pb[k]["nDCG@10"] for k in pb]
    out = {
        "split": "validation",
        "n_queries": len(base),
        "rewriter": provider.id,
        "variants_requested": a.n,
        "mean_variants_returned": statistics.mean(n_var),
        "rewrite_seconds_mean": statistics.mean(secs),
        "bm25": evaluate(qr, base),
        "bm25_multi_query_rrf": evaluate(qr, multi),
        "queries_improved": sum(d > 1e-9 for d in diffs),
        "queries_worse": sum(d < -1e-9 for d in diffs),
        "mean_ndcg10_delta": statistics.mean(diffs),
    }
    print(json.dumps(out, indent=2))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
