"""Scalability experiment: exact (IndexFlatIP) versus HNSW search over 100,000 distinct real documents.

This is NOT a relevance evaluation and shares no data with the SciFact experiments. It measures how
approximate search trades recall of the exact top-10 for latency, build time, size and memory when
the collection is 20x larger than SciFact. Documents: BEIR Quora (a public collection of duplicate-
question pairs; Quora's dataset release is for research use, so the data is downloaded locally by
ir_datasets, kept in a git-ignored directory and never redistributed).

  python -m evidence_search.scale plan                        # resource estimate, no download
  python -m evidence_search.scale run --n-docs 5000 --n-queries 100 --out-dir artifacts/scale/wiring
  python -m evidence_search.scale run                         # the full 100,000 x 1,000 run
  python -m evidence_search.scale report --run <run dir>      # table + recall-vs-latency plot
Everything is seeded (42). Sizes in the output are the sizes actually used."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
import sys
import threading
import time
from pathlib import Path

import numpy as np

from . import runs

SEED = 42
DIM = 384
M, EF_CONSTRUCTION = 32, 200
EF_SEARCH = [16, 32, 64, 128, 256]
OUT = Path("artifacts/scale/quora")
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MAX_SEQ = 128  # Quora questions are short; MiniLM's own limit is 256


def norm_text(t: str) -> str:
    return re.sub(r"\s+", " ", t.strip().lower())


def sample_corpus_and_queries(
    docs: list[tuple[str, str]],
    queries: list[tuple[str, str]],
    n_docs: int,
    n_queries: int,
    seed: int = SEED,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Deterministic sample with distinct texts and NO exact query text inside the corpus sample.

    Queries are picked first (seeded); any document whose normalised text equals ANY candidate
    query text is excluded; duplicates by normalised text are dropped; then n_docs are sampled."""
    q_texts = {norm_text(t) for _, t in queries}
    seen, pool = set(), []
    for did, text in sorted(docs):  # sorted by id for a stable order
        key = norm_text(text)
        if not key or key in seen or key in q_texts:
            continue
        seen.add(key)
        pool.append((did, text))
    if len(pool) < n_docs:
        raise ValueError(f"only {len(pool)} distinct non-query documents available, need {n_docs}")
    rng = random.Random(seed)
    corpus = sorted(rng.sample(pool, n_docs))
    corpus_keys = {norm_text(t) for _, t in corpus}
    qpool = sorted({q for q in queries if norm_text(q[1]) and norm_text(q[1]) not in corpus_keys})
    if len(qpool) < n_queries:
        raise ValueError(f"only {len(qpool)} usable queries, need {n_queries}")
    qs = sorted(random.Random(seed + 1).sample(qpool, n_queries))
    assert not ({norm_text(t) for _, t in qs} & corpus_keys)
    return corpus, qs


def percentile(vals: list[float], p: float) -> float:
    s = sorted(vals)
    return s[min(len(s) - 1, int(p * len(s)))]


class PeakRss(threading.Thread):
    def __init__(self, period: float = 0.2):
        import psutil

        super().__init__(daemon=True)
        self.p, self.period, self.peak = psutil.Process(), period, 0
        self._halt = threading.Event()

    def run(self) -> None:
        while not self._halt.is_set():
            self.peak = max(self.peak, self.p.memory_info().rss)
            self._halt.wait(self.period)

    def stop(self) -> int:
        self._halt.set()
        self.join(timeout=5)
        self.peak = max(self.peak, self.p.memory_info().rss)
        return self.peak


def estimate(n_docs: int, encode_docs_per_s: float | None = None) -> dict:
    vec = n_docs * DIM * 4
    hnsw_graph = n_docs * (
        M * 2 * 4 + 4 * 8
    )  # level-0 links (2M x int32) + level bookkeeping, rough
    return {
        "n_docs": n_docs,
        "vectors_bytes": vec,
        "flat_index_bytes": vec,
        "hnsw_index_bytes_estimate": vec + hnsw_graph,
        "ram_peak_bytes_estimate": 3 * vec
        + hnsw_graph
        + 600 * 2**20,  # vectors x3 + graph + models/runtime
        "disk_total_bytes_estimate": 3 * vec + hnsw_graph,
        "encode_seconds_estimate": (n_docs / encode_docs_per_s) if encode_docs_per_s else None,
        "hnsw_build_seconds_estimate": "1-5 minutes with 6 threads at 100k x 384 (M=32, efC=200)",
    }


def load_quora(n_docs_hint: int = 0):
    import ir_datasets

    ds = ir_datasets.load("beir/quora/test")
    docs = [(d.doc_id, d.text) for d in ds.docs_iter()]
    queries = [(q.query_id, q.text) for q in ds.queries_iter()]
    return docs, queries


def encode_all(texts: list[str], batch: int = 128) -> tuple[np.ndarray, float]:
    from .dense import Encoder

    enc = Encoder(MODEL, max_seq_length=MAX_SEQ)
    t = time.perf_counter()
    v = enc.encode(texts, batch_size=batch)
    return v, time.perf_counter() - t


def cmd_plan(a) -> int:
    from .dense import Encoder

    enc = Encoder(MODEL, max_seq_length=MAX_SEQ)
    sample = ["how do i learn to play the guitar quickly and effectively as an adult"] * 512
    t = time.perf_counter()
    enc.encode(sample, batch_size=128)
    rate = 512 / (time.perf_counter() - t)
    est = estimate(a.n_docs, rate)
    est["measured_encode_docs_per_s_on_this_machine"] = rate
    print(json.dumps(est, indent=2))
    return 0


def cmd_run(a) -> int:
    import faiss
    import psutil

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = {
        "experiment": "faiss-flat-vs-hnsw",
        "collection": "beir/quora/test (documents and queries), local only",
        "n_docs": a.n_docs,
        "n_queries": a.n_queries,
        "seed": SEED,
        "model": MODEL,
        "max_seq_length": MAX_SEQ,
        "hnsw": {
            "M": M,
            "efConstruction": EF_CONSTRUCTION,
            "efSearch": EF_SEARCH,
            "metric": "inner_product",
        },
        "threads_build_and_batch": a.threads,
        "threads_batch_one_latency": 1,
        "faiss": faiss.__version__,
        "cpu_logical": psutil.cpu_count(),
    }
    rd = runs.new_run_dir("scale-test", cfg, run_id=a.run_id)
    t0 = time.perf_counter()
    docs, queries = load_quora()
    corpus, qs = sample_corpus_and_queries(docs, queries, a.n_docs, a.n_queries)
    del docs
    print(
        f"sampled {len(corpus)} docs, {len(qs)} queries in {time.perf_counter() - t0:.0f}s",
        flush=True,
    )
    manifest = {
        "corpus_ids_sha256": hashlib.sha256("\n".join(i for i, _ in corpus).encode()).hexdigest(),
        "query_ids_sha256": hashlib.sha256("\n".join(i for i, _ in qs).encode()).hexdigest(),
        "n_docs": len(corpus),
        "n_queries": len(qs),
        "distinct_normalised_texts": len({norm_text(t) for _, t in corpus}),
        "exact_query_text_matches_in_corpus": 0,
    }
    runs.write_json(rd / "sample_manifest.json", manifest)
    (rd / "corpus_ids.json").write_text(json.dumps([i for i, _ in corpus]), encoding="utf-8")

    vec_path = out / f"vectors_{len(corpus)}.npy"
    if vec_path.exists():
        vecs, enc_s = np.load(vec_path), None
    else:
        vecs, enc_s = encode_all([t for _, t in corpus])
        np.save(vec_path, vecs)
    assert vecs.dtype == np.float32 and vecs.shape == (len(corpus), DIM)
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-4), "vectors are not unit norm"
    faiss.omp_set_num_threads(a.threads)

    # query encoding, measured separately (batch of one, like a live request)
    from .dense import Encoder

    enc = Encoder(MODEL, max_seq_length=MAX_SEQ)
    enc.encode(["warm up"])
    qlat, qvecs = [], []
    for _, text in qs:
        t = time.perf_counter()
        qvecs.append(enc.encode([text])[0])
        qlat.append((time.perf_counter() - t) * 1000)
    qv = np.ascontiguousarray(np.stack(qvecs), dtype=np.float32)
    res: dict = {
        "doc_encoding_seconds": enc_s,
        "doc_encoding_note": None if enc_s else "vectors reused from an earlier identical sample",
        "query_encode_ms": {
            "p50": percentile(qlat, 0.5),
            "p95": percentile(qlat, 0.95),
            "p99": percentile(qlat, 0.99),
        },
    }

    def timed_batch_one(index, queries):
        faiss.omp_set_num_threads(1)
        lat, ids = [], []
        index.search(queries[:1], 10)  # warm
        for q in queries:
            t = time.perf_counter()
            _, i = index.search(q[None, :], 10)
            lat.append((time.perf_counter() - t) * 1000)
            ids.append(i[0])
        faiss.omp_set_num_threads(a.threads)
        return lat, np.stack(ids)

    def batch_throughput(index, queries):
        faiss.omp_set_num_threads(a.threads)
        t = time.perf_counter()
        index.search(queries, 10)
        return len(queries) / (time.perf_counter() - t)

    def sized(index, name):
        p = rd / f"{name}.faissindex"
        faiss.write_index(index, str(p))
        n = p.stat().st_size
        p.unlink()  # sizes are recorded; the 100k graph is rebuilt in seconds-minutes if needed
        return n

    # exact baseline
    sampler = PeakRss()
    sampler.start()
    t = time.perf_counter()
    flat = faiss.IndexFlatIP(DIM)
    flat.add(vecs)
    build_flat = time.perf_counter() - t
    lat, exact_ids = timed_batch_one(flat, qv)
    # independent check of the exact index against plain numpy on a sample of queries
    for k in range(0, len(qs), max(1, len(qs) // 20)):
        brute = np.argsort(-(vecs @ qv[k]), kind="stable")[:10]
        assert set(brute[:10]) == set(exact_ids[k][:10]), "IndexFlatIP disagrees with numpy"
    res["flat"] = {
        "build_s": build_flat,
        "serialized_bytes": sized(flat, "flat"),
        "p50_ms": percentile(lat, 0.5),
        "p95_ms": percentile(lat, 0.95),
        "p99_ms": percentile(lat, 0.99),
        "batch_qps": batch_throughput(flat, qv),
        "recall_at_10_vs_exact": 1.0,
        "sampled_peak_rss_mb": sampler.stop() / 2**20,
    }
    print(
        "flat",
        {k: round(v, 3) if isinstance(v, float) else v for k, v in res["flat"].items()},
        flush=True,
    )

    # HNSW
    sampler = PeakRss()
    sampler.start()
    t = time.perf_counter()
    hnsw = faiss.IndexHNSWFlat(DIM, M, faiss.METRIC_INNER_PRODUCT)
    hnsw.hnsw.efConstruction = EF_CONSTRUCTION
    hnsw.add(vecs)
    build_h = time.perf_counter() - t
    build_peak = sampler.stop() / 2**20
    res["hnsw"] = {
        "build_s": build_h,
        "build_threads": a.threads,
        "serialized_bytes": sized(hnsw, "hnsw"),
        "sampled_peak_rss_mb_during_build": build_peak,
        "by_ef_search": {},
    }
    for ef in EF_SEARCH:
        hnsw.hnsw.efSearch = ef
        sampler = PeakRss()
        sampler.start()
        lat, ids = timed_batch_one(hnsw, qv)
        overlap = float(
            np.mean([len(set(ids[k][:10]) & set(exact_ids[k][:10])) / 10 for k in range(len(qs))])
        )
        res["hnsw"]["by_ef_search"][str(ef)] = {
            "p50_ms": percentile(lat, 0.5),
            "p95_ms": percentile(lat, 0.95),
            "p99_ms": percentile(lat, 0.99),
            "mean_ms": statistics.mean(lat),
            "batch_qps": batch_throughput(hnsw, qv),
            "mean_overlap_at_10_vs_exact": overlap,
            "sampled_peak_rss_mb": sampler.stop() / 2**20,
        }
        print(
            "hnsw efSearch",
            ef,
            {k: round(v, 3) for k, v in res["hnsw"]["by_ef_search"][str(ef)].items()},
            flush=True,
        )
    runs.write_json(rd / "results.json", res)
    runs.write_json(rd / "query_ids.json", [i for i, _ in qs])
    print("run dir:", rd)
    return 0


def cmd_report(a) -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rd = Path(a.run)
    cfg = json.loads((rd / "config.json").read_text(encoding="utf-8"))
    res = json.loads((rd / "results.json").read_text(encoding="utf-8"))
    man = json.loads((rd / "sample_manifest.json").read_text(encoding="utf-8"))
    fl, h = res["flat"], res["hnsw"]
    mb = lambda b: f"{b / 2**20:.0f}"  # noqa: E731
    L = [
        f"# FAISS exact vs HNSW at {man['n_docs']:,} documents (scalability experiment)",
        "",
        f"_Run `{rd.name}`. Separate from the SciFact relevance evaluation: no relevance labels are used. "
        f"Collection: BEIR Quora, **{man['n_docs']:,} distinct documents** and **{man['n_queries']:,} disjoint query texts** "
        f"(no exact query text appears in the corpus sample; seed {cfg['seed']}). Encoder: {cfg['model']} (pretrained, "
        f"unit-norm float32, max_seq_length {cfg['max_seq_length']}). Inner product on identical vectors; build and batched throughput "
        f"use {cfg['threads_build_and_batch']} threads; batch-one latency uses 1 thread for both index types; faiss {cfg['faiss']}._",
        "",
        "| index | build s | serialized MiB | P50 ms | P95 ms | P99 ms | batched q/s | mean top-10 overlap with exact | sampled peak RSS MiB |",
        "|---|---|---|---|---|---|---|---|---|",
        f"| IndexFlatIP (exact) | {fl['build_s']:.1f} | {mb(fl['serialized_bytes'])} | {fl['p50_ms']:.2f} | {fl['p95_ms']:.2f} | {fl['p99_ms']:.2f} | {fl['batch_qps']:.0f} | 1.000 | {fl['sampled_peak_rss_mb']:.0f} |",
    ]
    for ef, r in h["by_ef_search"].items():
        L.append(
            f"| HNSW M={cfg['hnsw']['M']} efC={cfg['hnsw']['efConstruction']} efSearch={ef} | {h['build_s']:.1f} | {mb(h['serialized_bytes'])} | "
            f"{r['p50_ms']:.2f} | {r['p95_ms']:.2f} | {r['p99_ms']:.2f} | {r['batch_qps']:.0f} | {r['mean_overlap_at_10_vs_exact']:.3f} | {r['sampled_peak_rss_mb']:.0f} |"
        )
    qe = res["query_encode_ms"]
    L += [
        "",
        f"Query encoding (separate, batch of one, MiniLM on CPU): P50 {qe['p50']:.1f} ms, P95 {qe['p95']:.1f} ms, P99 {qe['p99']:.1f} ms. "
        f"This is paid on every query whichever index is used. Document encoding: "
        + (
            f"{res['doc_encoding_seconds']:.0f} s."
            if res["doc_encoding_seconds"]
            else "reused from an identical earlier sample."
        ),
        "",
    ]
    best = max(h["by_ef_search"].items(), key=lambda kv: kv[1]["mean_overlap_at_10_vs_exact"])
    L += ["## What these numbers support", ""]
    fastest_ok = [
        (ef, r) for ef, r in h["by_ef_search"].items() if r["mean_overlap_at_10_vs_exact"] >= 0.95
    ]
    if fastest_ok:
        ef, r = min(fastest_ok, key=lambda kv: kv[1]["p50_ms"])
        L.append(
            f"- HNSW reaches >= 0.95 top-10 overlap with exact search at efSearch={ef} with P50 {r['p50_ms']:.2f} ms versus {fl['p50_ms']:.2f} ms for exact search "
            f"({fl['p50_ms'] / r['p50_ms']:.1f}x)."
        )
    else:
        L.append(
            f"- No tested efSearch reached 0.95 overlap; the best was {best[1]['mean_overlap_at_10_vs_exact']:.3f} at efSearch={best[0]}."
        )
    L.append(
        f"- Exact search at this size costs P50 {fl['p50_ms']:.2f} ms per query on one thread, against {qe['p50']:.1f} ms to encode the query: "
        + (
            "encoding dominates, so ANN would not change user-visible latency much here."
            if fl["p50_ms"] < qe["p50"]
            else "search is the larger share, so an ANN index can matter."
        )
    )
    L.append(
        f"- HNSW costs {h['build_s']:.0f} s to build (vs {fl['build_s']:.1f} s) and {mb(h['serialized_bytes'])} MiB on disk (vs {mb(fl['serialized_bytes'])} MiB; MiB = 2^20 bytes)."
    )
    L += [
        "- Limits: one collection, one encoder, one machine, one seed; Quora questions are short and unlike scientific abstracts; "
        "overlap with the exact top-10 measures approximation error, not relevance. Results at other sizes are not implied.",
        "",
    ]
    Path(a.out).write_text("\n".join(L), encoding="utf-8")
    xs = [r["mean_overlap_at_10_vs_exact"] for r in h["by_ef_search"].values()]
    ys = [r["p50_ms"] for r in h["by_ef_search"].values()]
    fig, ax = plt.subplots(figsize=(6.2, 4))
    ax.plot(xs, ys, "o-", label="HNSW (efSearch 16 to 256)")
    for ef, x, y in zip(h["by_ef_search"], xs, ys, strict=True):
        ax.annotate(ef, (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax.plot([1.0], [fl["p50_ms"]], "s", color="C3", label="exact IndexFlatIP")
    ax.set_xlabel("mean top-10 overlap with exact search")
    ax.set_ylabel("batch-one P50 latency (ms, 1 thread)")
    ax.set_title(f"Recall vs latency, {man['n_docs']:,} docs")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(a.plot, dpi=130)
    print("wrote", a.out, a.plot)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("cmd", choices=["plan", "run", "report"])
    p.add_argument("--n-docs", type=int, default=100_000)
    p.add_argument("--n-queries", type=int, default=1_000)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--out-dir", default=str(OUT))
    p.add_argument("--run-id", default=None)
    p.add_argument("--run")
    p.add_argument("--out", default="docs/scale_experiment.md")
    p.add_argument("--plot", default="docs/scale_recall_latency.png")
    a = p.parse_args(argv)
    return {"plan": cmd_plan, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
