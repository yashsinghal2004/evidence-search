"""G: bounded supervised fine-tuning of the cross-encoder (TRAIN split only).

Pairs: (query, positive) label 1 and up to 3 filtered first-stage candidates per positive with
label 0. Candidates not judged relevant are treated as negatives, which is noisy: unjudged
documents can be relevant (false negatives), so G's training signal is imperfect by design.
Loss: BCEWithLogits on the single raw logit (the model applies NO sigmoid itself, so there is
no double sigmoid)."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import data, resolve, runs
from .corpus import load_qrels
from .firststage import file_hash
from .metrics import evaluate
from .pipeline import dev_data, load_searcher
from .rerank import CrossEncoder, rerank_ids
from .split import load_split

N_NEG = 3
NEG_DEPTH = 30


def build_pairs(searcher, queries, qrels, seed: int):
    rng = random.Random(seed)
    pairs, stats = [], {"pos": 0, "neg": 0}
    for q in queries:
        pos = [d for d, r in qrels.get(q["id"], {}).items() if r > 0]
        if not pos:
            continue
        rows, _ = searcher.rank(q["text"], "hybrid", NEG_DEPTH)
        pool = [r["id"] for r in rows if r["id"] not in set(pos)]
        for p in sorted(pos)[:1]:  # one positive per query (bounded experiment)
            pairs.append((q["text"], p, 1.0))
            stats["pos"] += 1
            for n in rng.sample(pool, min(N_NEG, len(pool))):
                pairs.append((q["text"], n, 0.0))
                stats["neg"] += 1
    rng.shuffle(pairs)
    return pairs, stats


def preflight(a) -> tuple[dict, list[str]]:
    """Resolve every input path and report what is missing, without loading any model."""
    from .firststage import CandidateError, resolve_first_stage, validate_first_stage

    report: dict = {}
    missing: list[str] = []

    def need(label: str, path: Path | str, ok: bool | None = None):
        ok = Path(path).exists() if ok is None else ok
        report[label] = {"path": str(path), "ok": ok}
        if not ok:
            missing.append(f"{label}: {path}")

    d = data.DATA_DIR
    for f in ("corpus.jsonl", "train_queries.jsonl", "train_qrels.tsv", "split.json"):
        need(f"data/{f}", d / f)
    need("negative-mining index (training negatives)", Path(a.index_dir) / "manifest.json")
    need("base cross-encoder", Path("models") / "ms-marco-MiniLM-L6-v2" / "model.safetensors")
    try:
        mdir, idir = resolve.retriever_paths(a.retriever, resolve.load_manifest())
        need(f"retriever {a.retriever} index (validation candidates)", idir / "manifest.json")
        fs = resolve_first_stage(a.first_stage, "hybrid")
        report["first-stage candidates"] = {"path": str(fs)}
        validate_first_stage(fs, retriever="hybrid", expect_index=str(idir))
        report["first-stage candidates"]["ok"] = True
        a.first_stage_path = fs
    except (CandidateError, FileNotFoundError, KeyError) as exc:
        report["first-stage candidates"] = {"ok": False, "error": str(exc)}
        missing.append(f"first-stage candidates: {exc}")
    out = Path(a.out) if a.out else None
    if out is not None and out.exists():
        missing.append(f"output checkpoint already exists (never overwritten): {out}")
    return report, missing


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument(
        "--first-stage",
        default=None,
        help="first_stage.json (or its run dir) of the hybrid first stage used for validation; "
        "default: the run pinned in the selection manifest",
    )
    p.add_argument(
        "--retriever", default="D1", help="trained retriever whose index made the candidates"
    )
    p.add_argument("--depth", type=int, default=20, help="rerank depth chosen for F")
    p.add_argument(
        "--index-dir",
        default="artifacts/index/minilm-base",
        help="index of the retriever that MINES TRAINING NEGATIVES (base MiniLM hybrid by default)",
    )
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-pairs", type=int, default=0, help="debug cap (0 = all)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--run-id", default=None, help="explicit run directory name")
    p.add_argument("--out", default=None, help="checkpoint dir (default: unique, per run)")
    p.add_argument("--preflight", "--dry-run", action="store_true", dest="preflight")
    a = p.parse_args(argv)
    report, missing = preflight(a)
    print(json.dumps(report, indent=2))
    if missing:
        print("PREFLIGHT FAILED:\n  " + "\n  ".join(missing))
        return 2
    print("preflight OK")
    if a.preflight:
        return 0
    a.first_stage = str(a.first_stage_path)
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    d = data.DATA_DIR
    train_ids = set(load_split(d)["train_ids"])
    tq = [q for q in data._read_jsonl(d / "train_queries.jsonl") if q["id"] in train_ids]
    tqrels = {q: m for q, m in load_qrels(d / "train_qrels.tsv").items() if q in train_ids}
    searcher = load_searcher(index_dir=Path(a.index_dir))
    pairs, stats = build_pairs(searcher, tq, tqrels, a.seed)
    if a.max_pairs:
        pairs = pairs[: a.max_pairs]
    ce = CrossEncoder()
    cfg = {
        "experiment": "G",
        "lr": a.lr,
        "epochs": 1,
        "batch_size": a.batch_size,
        "seed": a.seed,
        "n_pairs": len(pairs),
        "pair_stats": stats,
        "loss": "BCEWithLogits(single logit)",
        "depth": a.depth,
        "first_stage_file": a.first_stage,
        "first_stage_sha256": file_hash(Path(a.first_stage)),
        "negative_miner": {
            "what": "BM25 + encoder RRF (hybrid), top 30, TRAIN queries only",
            "index_dir": a.index_dir,
            "note": "not the validation first stage",
        },
        "validation_candidates": {
            "what": "hybrid first stage from the first-stage file",
            "retriever": a.retriever,
            "file": a.first_stage,
        },
        "max_length": ce.max_length,
        "base_model": "cross-encoder/ms-marco-MiniLM-L6-v2",
        "base_revision": ce.revision,
    }
    rd = runs.new_run_dir("train-reranker-G", cfg, run_id=a.run_id)
    ckpt = Path(a.out) if a.out else Path("artifacts/models") / f"reranker-{rd.name}"
    if ckpt.exists():
        raise FileExistsError(f"refusing to overwrite checkpoint {ckpt}")
    cfg["checkpoint"] = str(ckpt)
    runs.write_json(rd / "config.json", cfg)
    print(f"checkpoint will be written to {ckpt}")
    docs = searcher.docs
    before = {k: v.clone() for k, v in ce.model.state_dict().items()}
    opt = torch.optim.AdamW(ce.model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = (len(pairs) + a.batch_size - 1) // a.batch_size
    warm = max(1, int(0.1 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / max(1, steps - warm))
    )
    lossf = torch.nn.BCEWithLogitsLoss()
    ce.model.train()
    curve, t0 = [], time.perf_counter()
    for s in range(steps):
        b = pairs[s * a.batch_size : (s + 1) * a.batch_size]
        enc = ce.tokenizer(
            [x[0] for x in b],
            [docs[x[1]].full_text for x in b],
            padding=True,
            truncation="only_second",
            max_length=ce.max_length,
            return_tensors="pt",
        )
        logits = ce.model(**enc).logits.reshape(-1)
        loss = lossf(logits, torch.tensor([x[2] for x in b]))
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite loss")
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ce.model.parameters(), 1.0)
        opt.step()
        sched.step()
        curve.append({"step": s + 1, "loss": float(loss.detach())})
        if (s + 1) % 10 == 0:
            print(f"step {s + 1}/{steps} loss {float(loss.detach()):.4f}", flush=True)
    train_s = time.perf_counter() - t0
    ce.model.eval()
    changed = sum(not torch.equal(before[k], v) for k, v in ce.model.state_dict().items())
    ce.model.save_pretrained(ckpt)
    ce.tokenizer.save_pretrained(ckpt)

    queries, qrels = dev_data()
    first = json.loads(Path(a.first_stage).read_text())
    run = {}
    for q in queries:
        ids = first[q["id"]]
        sc = ce.score(q["text"], [docs[x] for x in ids[: a.depth]])
        run[q["id"]] = rerank_ids(ids, sc, a.depth)
    res = {
        "G": evaluate(qrels, run),
        "first_stage": evaluate(qrels, first),
        "weights_changed_tensors": changed,
        "train_seconds": train_s,
        "checkpoint": str(ckpt),
    }
    runs.write_json(rd / "metrics.json", res)
    runs.write_json(rd / "train_curve.json", curve)
    runs.write_json(rd / "rankings.json", run)
    print(json.dumps(res, indent=1))
    print(
        "run dir:",
        rd,
        "mean loss first/last 10:",
        np.mean([c["loss"] for c in curve[:10]]),
        np.mean([c["loss"] for c in curve[-10:]]),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
