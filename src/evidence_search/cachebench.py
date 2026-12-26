"""Caching experiment on the real models: each layer off/on, one variable at a time.

    python -m evidence_search.cachebench --variant E --n 200 --repeat-fraction 0.5
    python -m evidence_search.cachebench --variant G --n 60  --repeat-fraction 0.5

Validation queries only (never the official test set). Closed-loop, one request at a time, the
same request sequence and the same loaded models for every condition. Repetition in the real
world is UNKNOWN (there is no usage log), so the repeat fraction is a stated assumption and the
result describes that mix only. Writes a new runs/ directory."""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import psutil

from . import runs
from .loader import load_registry

CONDITIONS = {
    "off": (False, False),
    "embedding_only": (True, False),
    "result_only": (False, True),
    "both": (True, True),
}


def val_queries(n_unique: int, seed: int = 42) -> list[str]:
    split = json.loads(Path("artifacts/data/scifact/split.json").read_text(encoding="utf-8"))
    val = set(split["val_ids"])
    qs = [
        json.loads(x) for x in open("artifacts/data/scifact/train_queries.jsonl", encoding="utf-8")
    ]
    texts = [q["text"] for q in qs if str(q["id"]) in {str(v) for v in val}]
    random.Random(seed).shuffle(texts)
    return texts[:n_unique]


def sequence(
    queries: list[str], n: int, repeat_fraction: float, seed: int = 42
) -> list[tuple[str, bool]]:
    """(query, is_repeat) pairs: each request repeats an earlier query with prob repeat_fraction."""
    rng, seen, out, fresh = random.Random(seed), [], [], iter(queries)
    while len(out) < n:
        if seen and rng.random() < repeat_fraction:
            out.append((rng.choice(seen), True))
        else:
            try:
                q = next(fresh)
            except StopIteration:
                out.append((rng.choice(seen), True))
                continue
            seen.append(q)
            out.append((q, False))
    return out


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))] if xs else None


def run_condition(variant, seq, emb, res):
    s = variant.searcher
    s.disable_caches()
    if emb or res:
        s.enable_caches(f"bench|{variant.short_fingerprint}", 4096, 4096, 3600.0)
        if not emb:
            s.embed_cache.enabled = False
        if not res:
            s.result_cache.enabled = False
    proc, rss0 = psutil.Process(), psutil.Process().memory_info().rss
    lat, ranks, errors = [], [], 0
    for q, rep in seq:
        t = time.perf_counter()
        try:
            out = s.search(q, 10, variant.mode)
            ranks.append([r.doc_id for r in out.results])
        except Exception:
            errors += 1
            ranks.append(None)
        lat.append(((time.perf_counter() - t) * 1000, rep))
    cold = [ms for ms, rep in lat if not rep]
    warm = [ms for ms, rep in lat if rep]
    allv = [ms for ms, _ in lat]
    return {
        "latency_ms": {
            "all": {
                "n": len(allv),
                "p50": pct(allv, 0.5),
                "p95": pct(allv, 0.95),
                "mean": statistics.fmean(allv),
            },
            "first_occurrence": {"n": len(cold), "p50": pct(cold, 0.5), "p95": pct(cold, 0.95)},
            "repeat": {"n": len(warm), "p50": pct(warm, 0.5), "p95": pct(warm, 0.95)},
        },
        "cache": s.cache_stats(),
        "errors": errors,
        "rss_delta_mib": (proc.memory_info().rss - rss0) / 2**20,
    }, ranks


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="E")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--repeat-fraction", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    reg = load_registry(config_path="configs/variants.scifact.json", only=[a.variant])
    v = reg.get(a.variant)
    n_unique = max(1, round(a.n * (1 - a.repeat_fraction)) + 5)
    queries = val_queries(n_unique, a.seed)
    seq = sequence(queries, a.n, a.repeat_fraction, a.seed)
    for q, _ in seq[:3]:  # warm the model and BLAS threads outside the measurement
        v.searcher.disable_caches()
        v.searcher.search(q, 10, v.mode)
    cfg = {
        "kind": "cache-benchmark",
        "variant": a.variant,
        "n_requests": a.n,
        "repeat_fraction_assumed": a.repeat_fraction,
        "observed_repeat_fraction": sum(r for _, r in seq) / len(seq),
        "unique_queries": len({q for q, _ in seq}),
        "queries": "validation split only",
        "load": "closed loop, 1 request at a time",
        "seed": a.seed,
        "fingerprint": v.short_fingerprint,
        "data_version": reg.data_version,
    }
    d = runs.new_run_dir("cache-benchmark", cfg)
    results, base_ranks = {}, None
    for name, (emb, res) in CONDITIONS.items():
        r, ranks = run_condition(v, seq, emb, res)
        if base_ranks is None:
            base_ranks = ranks
        r["ranking_mismatches_vs_off"] = sum(x != y for x, y in zip(ranks, base_ranks, strict=True))
        results[name] = r
        print(name, r["latency_ms"]["all"], flush=True)
    runs.write_json(d / "results.json", results)
    (d / "report.md").write_text(render(cfg, results), encoding="utf-8")
    print(d)
    return d


def render(cfg: dict, res: dict) -> str:
    L = [
        f"# Cache benchmark, variant {cfg['variant']}",
        "",
        f"{cfg['n_requests']} sequential validation requests, {cfg['unique_queries']} unique, "
        f"observed repeat share {cfg['observed_repeat_fraction']:.2f} (assumed {cfg['repeat_fraction_assumed']}). "
        "Real-world repetition is unknown: this describes this mix only. Exact-match caches, one variable at a time.",
        "",
        "| Condition | n | P50 ms | P95 ms | first-seen P50 | repeat P50 | embed hits/lookups | result hits/lookups | rank mismatches | errors | RSS delta MiB |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    def hl(c):
        return "-" if not c else f"{c['hits']}/{c['eligible_lookups']}"

    f = lambda x: "-" if x is None else f"{x:.2f}"  # noqa: E731
    for name, r in res.items():
        lt, c = r["latency_ms"], r["cache"]
        L.append(
            f"| {name} | {lt['all']['n']} | {f(lt['all']['p50'])} | {f(lt['all']['p95'])} | "
            f"{f(lt['first_occurrence']['p50'])} | {f(lt['repeat']['p50'])} | "
            f"{hl(c['embedding']) if name in ('embedding_only', 'both') else '-'} | "
            f"{hl(c['result']) if name in ('result_only', 'both') else '-'} | "
            f"{r['ranking_mismatches_vs_off']} | {r['errors']} | {r['rss_delta_mib']:.1f} |"
        )
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
