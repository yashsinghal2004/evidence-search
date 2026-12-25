"""Cross-encoder reranking (F). The reranker only reorders a frozen first-stage candidate list:
it cannot recover a relevant document the first stage did not return (candidate recall at the
chosen depth is therefore an upper bound on what reranking can achieve)."""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import resolve, runs
from .metrics import evaluate
from .pipeline import dev_data, load_searcher
from .types import Document

CE_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"
MAX_LEN = 512


class CrossEncoder:
    def __init__(
        self, path: str | Path | None = None, max_length: int = MAX_LEN, batch_size: int = 16
    ):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        path = Path(path or Path("models") / CE_NAME.split("/")[-1])
        rev = path / "REVISION"
        self.revision = rev.read_text().strip() if rev.exists() else "unknown"
        self.tokenizer = AutoTokenizer.from_pretrained(str(path))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(path)).eval()
        if self.model.config.num_labels != 1:
            raise ValueError("expected a single-logit cross-encoder")
        self.max_length, self.batch_size = max_length, batch_size

    @torch.inference_mode()
    def score(self, query: str, docs: list[Document]) -> np.ndarray:
        """Raw relevance logits (higher = more relevant); NOT probabilities."""
        out = []
        for i in range(0, len(docs), self.batch_size):
            chunk = docs[i : i + self.batch_size]
            enc = self.tokenizer(
                [query] * len(chunk),
                [d.full_text for d in chunk],
                padding=True,
                truncation="only_second",
                max_length=self.max_length,
                return_tensors="pt",
            )
            out.append(self.model(**enc).logits.reshape(-1).float().numpy())
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def rerank_ids(ids: list[str], scores: np.ndarray, depth: int) -> list[str]:
    """Reorder ids[:depth] by descending raw score (ties by id); ids[depth:] keep prior order."""
    n = min(depth, len(ids), len(scores))  # never drop candidates lacking a score
    head = sorted(
        zip(ids[:n], scores[:n], strict=True), key=lambda t: (-round(float(t[1]), 6), t[0])
    )
    return [d for d, _ in head] + list(ids[n:])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--retriever", default=None, help="trained retriever name, e.g. D1 (manifest)")
    p.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--index-dir", default="artifacts/index/minilm-base")
    p.add_argument("--first-stage", default="hybrid", choices=["hybrid", "dense", "bm25"])
    p.add_argument("--depths", default="10,20,50")
    p.add_argument("--latency-queries", type=int, default=30)
    p.add_argument("--threads", type=int, default=6)
    a = p.parse_args(argv)
    if a.retriever:  # manifest-selected epoch, never a hardcoded checkpoint
        model_dir, index_dir = resolve.retriever_paths(a.retriever, resolve.load_manifest())
        a.model, a.index_dir = str(model_dir), str(index_dir)
    torch.set_num_threads(a.threads)
    depths = [int(x) for x in a.depths.split(",")]
    queries, qrels = dev_data()
    s = load_searcher(a.model, Path(a.index_dir))
    ce = CrossEncoder()
    cfg = {
        "split": "validation",
        "first_stage": a.first_stage,
        "index": a.index_dir,
        "encoder": a.model,
        "depths": depths,
        "cross_encoder": CE_NAME,
        "cross_encoder_revision": ce.revision,
        "max_length": ce.max_length,
        "batch_size": ce.batch_size,
        "padding": "longest-in-batch",
        "truncation": "only_second",
        "threads": a.threads,
        "n_queries": len(queries),
    }
    rd = runs.new_run_dir("rerank-dev", cfg)
    deepest = max(depths)
    first, scores_all = {}, {}
    t0 = time.perf_counter()
    for q in queries:  # frozen first stage, cached once
        rows, _ = s.rank(q["text"], a.first_stage, 100)
        first[q["id"]] = [r["id"] for r in rows]
        docs = [s.docs[d] for d in first[q["id"]][:deepest]]
        scores_all[q["id"]] = ce.score(q["text"], docs)
    score_s = time.perf_counter() - t0
    runs.write_json(rd / "first_stage.json", first)
    runs.write_json(rd / "ce_scores.json", {k: v.tolist() for k, v in scores_all.items()})
    result = {"first_stage_only": evaluate(qrels, first)}
    result["first_stage_only"]["latency_note"] = "see eval-dev for first-stage latency"
    runs.write_json(rd / "per_query_rankings_first.json", first)
    rankings = {}
    for d in depths:
        run = {q: rerank_ids(first[q], scores_all[q], d) for q in first}
        rankings[d] = run
        cand_recall = np.mean(
            [
                len(set(first[q][:d]) & {x for x, r in qrels[q].items() if r > 0})
                / max(1, sum(r > 0 for r in qrels[q].values()))
                for q in qrels
            ]
        )
        # timed separately per depth on a seeded subset (single query at a time, warm)
        sub = random.Random(42).sample(queries, min(a.latency_queries, len(queries)))
        ce.score(sub[0]["text"], [s.docs[x] for x in first[sub[0]["id"]][:d]])  # warm
        lat = []
        for q in sub:
            t = time.perf_counter()
            ce.score(q["text"], [s.docs[x] for x in first[q["id"]][:d]])
            lat.append((time.perf_counter() - t) * 1000)
        lat.sort()
        result[f"rerank@{d}"] = {
            **evaluate(qrels, run),
            "candidate_recall_at_depth": float(cand_recall),
            "ce_latency_ms_p50": lat[len(lat) // 2],
            "ce_latency_ms_p95": lat[max(0, int(0.95 * len(lat)) - 1)],
            "ce_latency_ms_mean": statistics.mean(lat),
            "latency_n": len(lat),
        }
    runs.write_json(rd / "metrics.json", result)
    runs.write_json(rd / "rankings.json", {str(k): v for k, v in rankings.items()})
    print(
        json.dumps(
            {
                k: {m: round(v, 4) for m, v in r.items() if isinstance(v, float)}
                for k, r in result.items()
            },
            indent=1,
        )
    )
    print(f"scoring pass {score_s:.0f}s; run dir: {rd}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
