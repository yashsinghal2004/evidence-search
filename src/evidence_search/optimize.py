"""ONNX export / dynamic INT8 quantization of the cross-encoder and an identical-input benchmark.

Backends compared on the SAME query-document pairs, hardware and thread count:
  torch_fp32, onnx_fp32, onnx_int8 (dynamic weight quantization, CPU).
Each backend runs in its own subprocess so peak RSS is attributable to it alone.
FP16-vs-FP32 on GPU is NOT measured here: this machine's torch is a CPU build."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil

from . import runs
from .metrics import evaluate
from .rerank import CE_NAME, CrossEncoder, rerank_ids

OUT = Path("artifacts/onnx")
BACKENDS = ("torch_fp32", "onnx_fp32", "onnx_int8")


def export(ce: CrossEncoder, out: Path = OUT) -> dict:
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out.mkdir(parents=True, exist_ok=True)
    fp32, int8 = out / "model_fp32.onnx", out / "model_int8.onnx"
    if fp32.exists() or int8.exists():
        print(f"ONNX files already exist in {out}; not overwriting (remove them to re-export)")
        return {
            "fp32_bytes": fp32.stat().st_size,
            "int8_bytes": int8.stat().st_size,
            "reused": True,
        }
    enc = ce.tokenizer(["a query"], ["a document about things"], return_tensors="pt", padding=True)
    names = ["input_ids", "attention_mask", "token_type_ids"]
    inputs = tuple(enc[n] for n in names)
    ax = {n: {0: "batch", 1: "seq"} for n in names}
    ax["logits"] = {0: "batch"}
    torch.onnx.export(
        ce.model,
        inputs,
        str(fp32),
        input_names=names,
        output_names=["logits"],
        dynamic_axes=ax,
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)
    return {"fp32_bytes": fp32.stat().st_size, "int8_bytes": int8.stat().st_size}


class OnnxCrossEncoder:
    def __init__(self, onnx_path: Path, ce: CrossEncoder, threads: int):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
        self.sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
        self.tokenizer, self.max_length, self.batch_size = (
            ce.tokenizer,
            ce.max_length,
            ce.batch_size,
        )
        self.in_names = {i.name for i in self.sess.get_inputs()}

    def score(self, query, docs):
        out = []
        for i in range(0, len(docs), self.batch_size):
            chunk = docs[i : i + self.batch_size]
            enc = self.tokenizer(
                [query] * len(chunk),
                [d.full_text for d in chunk],
                padding=True,
                truncation="only_second",
                max_length=self.max_length,
                return_tensors="np",
            )
            feed = {k: v.astype(np.int64) for k, v in enc.items() if k in self.in_names}
            out.append(self.sess.run(["logits"], feed)[0].reshape(-1).astype(np.float32))
        return np.concatenate(out)


def run_backend(
    backend: str,
    first_stage: dict,
    queries: dict,
    docs: dict,
    depth: int,
    n_queries: int,
    threads: int,
    out_npy: Path,
    model_dir: Path | None = None,
    onnx_dir: Path = OUT,
) -> dict:
    import torch

    torch.set_num_threads(threads)
    proc = psutil.Process()
    ce = CrossEncoder(model_dir)
    model = (
        ce
        if backend == "torch_fp32"
        else OnnxCrossEncoder(
            onnx_dir / ("model_fp32.onnx" if backend == "onnx_fp32" else "model_int8.onnx"),
            ce,
            threads,
        )
    )
    qids = sorted(first_stage)[:n_queries]
    model.score(queries[qids[0]], [docs[d] for d in first_stage[qids[0]][:depth]])  # warm
    peak, lat, all_scores = proc.memory_info().rss, [], {}
    t_all = time.perf_counter()
    for q in qids:
        cand = [docs[d] for d in first_stage[q][:depth]]
        t = time.perf_counter()
        all_scores[q] = model.score(queries[q], cand)
        lat.append((time.perf_counter() - t) * 1000)
        peak = max(peak, proc.memory_info().rss)
    wall = time.perf_counter() - t_all
    np.save(out_npy, np.array([all_scores[q] for q in qids], dtype=np.float32))
    lat.sort()
    return {
        "backend": backend,
        "n_queries": len(qids),
        "depth": depth,
        "threads": threads,
        "pairs": len(qids) * depth,
        "pairs_per_s": len(qids) * depth / wall,
        "latency_ms_p50": lat[len(lat) // 2],
        "latency_ms_p95": lat[int(0.95 * len(lat)) - 1],
        "peak_rss_mb": peak / 2**20,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["export", "bench", "_backend"])
    p.add_argument("--first-stage", default=None, help="first_stage.json (default: newest E run)")
    p.add_argument("--depth", type=int, default=20)
    p.add_argument("--n-queries", type=int, default=121)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--backend")
    p.add_argument("--out")
    p.add_argument("--model", default=None, help="cross-encoder dir (default: pretrained)")
    p.add_argument("--onnx-dir", default=str(OUT), help="where ONNX files are written/read")
    p.add_argument("--tag", default=None, help="name for a NEW run kind (onnx-compare-<tag>)")
    a = p.parse_args(argv)
    model_dir = Path(a.model) if a.model else None
    onnx_dir = Path(a.onnx_dir)
    if not a.first_stage and a.cmd != "export":
        a.first_stage = str(
            runs.find_run("rerank-dev", lambda c: c["first_stage"] == "hybrid") / "first_stage.json"
        )

    from . import data
    from .corpus import load_corpus
    from .pipeline import dev_data

    if a.cmd == "export":
        info = export(CrossEncoder(model_dir), onnx_dir)
        print(json.dumps(info))
        return 0
    docs = {d.id: d for d in load_corpus(data.DATA_DIR / "corpus.jsonl")}
    queries_l, qrels = dev_data()
    queries = {q["id"]: q["text"] for q in queries_l}
    first = json.loads(Path(a.first_stage).read_text())
    if a.cmd == "_backend":
        res = run_backend(
            a.backend,
            first,
            queries,
            docs,
            a.depth,
            a.n_queries,
            a.threads,
            Path(a.out),
            model_dir,
            onnx_dir,
        )
        print("RESULT " + json.dumps(res))
        return 0

    cfg = {
        "first_stage_file": a.first_stage,
        "depth": a.depth,
        "n_queries": a.n_queries,
        "threads": a.threads,
        "cross_encoder": CE_NAME if not model_dir else str(model_dir),
        "split": "validation",
    }
    rd = runs.new_run_dir(f"onnx-compare-{a.tag}" if a.tag else "benchmark-inference", cfg)
    results, logits = {}, {}
    for b in BACKENDS:
        npy = rd / f"{b}_logits.npy"
        out = subprocess.run(
            [
                sys.executable,
                "-m",
                "evidence_search.optimize",
                "_backend",
                "--backend",
                b,
                "--first-stage",
                a.first_stage,
                "--depth",
                str(a.depth),
                "--n-queries",
                str(a.n_queries),
                "--threads",
                str(a.threads),
                "--out",
                str(npy),
                *(["--model", a.model] if a.model else []),
                "--onnx-dir",
                a.onnx_dir,
            ],
            capture_output=True,
            text=True,
        )
        line = [x for x in out.stdout.splitlines() if x.startswith("RESULT ")]
        if not line:
            results[b] = {"error": out.stderr[-500:]}
            continue
        results[b] = json.loads(line[0][7:])
        logits[b] = np.load(npy)
    qids = sorted(first)[: a.n_queries]
    ref = logits["torch_fp32"]
    sizes = {
        "torch_fp32": (
            (model_dir or Path("models") / "ms-marco-MiniLM-L6-v2") / "model.safetensors"
        )
        .stat()
        .st_size,
        "onnx_fp32": (onnx_dir / "model_fp32.onnx").stat().st_size,
        "onnx_int8": (onnx_dir / "model_int8.onnx").stat().st_size,
    }
    for b, lg in logits.items():
        r = results[b]
        r["model_bytes"] = sizes[b]
        r["shape_ok"] = lg.shape == ref.shape
        r["finite"] = bool(np.isfinite(lg).all())
        r["max_abs_diff_vs_torch"] = float(np.abs(lg - ref).max())
        r["mean_abs_diff_vs_torch"] = float(np.abs(lg - ref).mean())
        overlaps, run = [], {}
        for i, q in enumerate(qids):
            ids = first[q]
            order = rerank_ids(ids, lg[i], a.depth)
            run[q] = order
            base = rerank_ids(ids, ref[i], a.depth)
            overlaps.append(len(set(order[:10]) & set(base[:10])) / 10)
        r["top10_overlap_vs_torch"] = float(np.mean(overlaps))
        sub = {q: qrels[q] for q in qids if q in qrels}
        r["ndcg10"] = evaluate(sub, run)["nDCG@10"]
        r["ndcg10_delta_vs_torch"] = (
            r["ndcg10"]
            - evaluate(sub, {q: rerank_ids(first[q], ref[i], a.depth) for i, q in enumerate(qids)})[
                "nDCG@10"
            ]
        )
    results["_notes"] = {
        "fp32_agreement_tolerance_abs": 1e-3,
        "gpu_fp16_vs_fp32": "NOT MEASURED: torch CPU build, no CUDA",
    }
    runs.write_json(rd / "benchmark.json", results)
    print(json.dumps(results, indent=1))
    print("run dir:", rd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
