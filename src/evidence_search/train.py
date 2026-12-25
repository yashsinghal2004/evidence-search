"""Fine-tune the bi-encoder (D0: positives + in-batch negatives; D1: + one hard negative).

Objective = MultipleNegativesRankingLoss: for query i, its positive is the target and every
other document in the batch is a negative; scores are scaled cosine similarities (scale 20).
Unlike the stock loss we MASK in-batch candidates that are known positives of query i (or
exact duplicates of its positive), because a "negative" that is actually relevant would punish
a correct retrieval. Uses only TRAIN-split pairs; validation is used for checkpoint selection."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import data, runs
from .corpus import load_corpus
from .dense import Encoder, build_index, make_spec
from .fusion import rrf
from .metrics import evaluate
from .mine import PAIRS_PATH
from .pipeline import dev_data
from .service import Searcher

SCALE = 20.0
MASKED = -1e4


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def contrastive_loss(q: torch.Tensor, docs: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
    """q: (B,d) unit vectors; docs: (M,d) unit vectors with docs[i] = positive of query i;
    allowed: (B,M) bool, False = known-positive/duplicate that must not act as a negative."""
    scores = SCALE * q @ docs.T
    scores = scores.masked_fill(~allowed, MASKED)
    return F.cross_entropy(scores, torch.arange(q.shape[0], device=q.device))


def allowed_mask(batch: list[dict], with_neg: bool) -> torch.Tensor:
    cols = [(b["positive_id"], b["positive_text"]) for b in batch]
    if with_neg:
        cols += [(b["negative_id"], b["negative_text"]) for b in batch]
    m = torch.ones(len(batch), len(cols), dtype=torch.bool)
    for i, b in enumerate(batch):
        known = set(b["query_positive_ids"])
        for j, (did, txt) in enumerate(cols):
            own = j == i
            if not own and (did in known or did == b["positive_id"] or txt == b["positive_text"]):
                m[i, j] = False
    return m


def make_batches(examples: list[dict], batch_size: int, rng: random.Random) -> list[list[dict]]:
    """Greedy shuffle-then-pack so no two examples in a batch share a query, positive or a
    document that is a known positive of the other (conflicts would be false negatives)."""
    order = examples[:]
    rng.shuffle(order)
    batches: list[list[dict]] = []
    for ex in order:
        for b in batches:
            if len(b) < batch_size and all(not _conflict(ex, o) for o in b):
                b.append(ex)
                break
        else:
            batches.append([ex])
    rng.shuffle(batches)
    return [b for b in batches if len(b) >= 2]  # a 1-example batch has no negatives


def _conflict(a: dict, b: dict) -> bool:
    docs_a = {a["positive_id"], a["negative_id"]}
    docs_b = {b["positive_id"], b["negative_id"]}
    return (
        a["query_id"] == b["query_id"]
        or bool(docs_a & docs_b)
        or bool(docs_a & set(b["query_positive_ids"]))
        or bool(docs_b & set(a["query_positive_ids"]))
    )


def embed(model, texts: list[str], device="cpu") -> torch.Tensor:
    feats = (model.preprocess if hasattr(model, "preprocess") else model.tokenize)(texts)
    feats = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in feats.items()}
    return F.normalize(model(feats)["sentence_embedding"], dim=-1)


def load_examples(pairs_path: Path, docs: dict) -> list[dict]:
    rows = [json.loads(line) for line in open(pairs_path, encoding="utf-8")]
    for r in rows:
        r["positive_text"] = docs[r["positive_id"]].full_text
        r["negative_text"] = docs[r["negative_id"]].full_text
    return rows


def train(
    model,
    examples,
    *,
    with_neg,
    epochs,
    batch_size,
    lr,
    warmup_ratio,
    seed,
    docs,
    on_epoch_end,
    max_steps: int | None = None,
):
    set_seed(seed)
    rng = random.Random(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps_per_epoch = len(make_batches(examples, batch_size, random.Random(seed)))
    total = steps_per_epoch * epochs
    warm = max(1, int(warmup_ratio * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm))
    )
    curve, step = [], 0
    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.perf_counter()
        for batch in make_batches(examples, batch_size, rng):
            q = embed(model, [b["query"] for b in batch])
            texts = [b["positive_text"] for b in batch]
            if with_neg:
                texts += [b["negative_text"] for b in batch]
            loss = contrastive_loss(q, embed(model, texts), allowed_mask(batch, with_neg))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step}")
            opt.zero_grad()
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            opt.step()
            sched.step()
            step += 1
            curve.append(
                {
                    "step": step,
                    "epoch": epoch,
                    "loss": float(loss.detach()),
                    "lr": sched.get_last_lr()[0],
                    "grad_norm": gn,
                    "batch": len(batch),
                }
            )
            if step % 10 == 0:
                print(f"epoch {epoch} step {step}/{total} loss {float(loss):.4f}", flush=True)
            if max_steps and step >= max_steps:
                return curve
        print(f"epoch {epoch} done in {time.perf_counter() - t0:.0f}s", flush=True)
        on_epoch_end(epoch, curve)
    return curve


def evaluate_checkpoint(ckpt: Path, name: str, docs_list, queries, qrels, bm25_searcher):
    """Re-encode the corpus with the checkpoint, write its index, score dense-only and E (RRF)."""
    enc = Encoder(str(ckpt))
    idx_dir = Path("artifacts/index") / name
    t = time.perf_counter()
    manifest = build_index(docs_list, enc, idx_dir)
    enc_s = time.perf_counter() - t
    from .dense import DenseIndex

    index = DenseIndex.load(idx_dir, make_spec(docs_list, enc))
    s = Searcher(docs_list, index, enc)
    dense_run, e_run = {}, {}
    for q in queries:
        qv = enc.encode([q["text"]])[0]
        d = [i for i, _ in index.search_vec(qv, 100)]
        b = [i for i, _ in bm25_searcher.bm25.search(q["text"], 100)]
        dense_run[q["id"]] = d
        e_run[q["id"]] = [i for i, _ in rrf({"bm25": b, "dense": d}, top_k=100)]
    del s
    return {
        "dense": evaluate(qrels, dense_run),
        "E_hybrid": evaluate(qrels, e_run),
        "index_dir": str(idx_dir),
        "encode_seconds": enc_s,
        "truncated_fraction": manifest["truncated_fraction"],
    }


def artifact_clashes(
    exp: str,
    epochs: int,
    models_root: Path = Path("artifacts/models"),
    index_root: Path = Path("artifacts/index"),
) -> list[str]:
    """Checkpoint/index paths of this experiment that already exist (they are never overwritten)."""
    paths = []
    for e in range(1, epochs + 1):
        paths += [models_root / exp / f"epoch{e}", index_root / f"{exp}-e{e}"]
    return [str(p) for p in paths if p.exists()]


def run_experiment(name: str, with_neg: bool, a) -> int:
    set_seed(a.seed)
    torch.set_num_threads(a.threads)
    docs_list = load_corpus(data.DATA_DIR / "corpus.jsonl")
    docs = {d.id: d for d in docs_list}
    queries, qrels = dev_data()
    examples = load_examples(PAIRS_PATH, docs)
    cfg = {
        "name": name,
        "with_hard_negatives": with_neg,
        "epochs": a.epochs,
        "batch_size": a.batch_size,
        "lr": a.lr,
        "warmup_ratio": 0.1,
        "seed": a.seed,
        "grad_clip": 1.0,
        "loss": "MNRL(masked)",
        "scale": SCALE,
        "max_seq_length": 256,
        "base_model": "sentence-transformers/all-MiniLM-L6-v2",
        "n_train_pairs": len(examples),
        "threads": a.threads,
        "precision": "fp32",
        "pairs_file": str(PAIRS_PATH),
    }
    tag = f"-{a.tag}" if a.tag else ""
    exp = f"{name}-seed{a.seed}{tag}"
    cfg["artifact_prefix"] = exp
    # never overwrite earlier checkpoints or indexes: fail before any training starts
    clashes = artifact_clashes(exp, a.epochs)
    if clashes:
        raise FileExistsError(
            f"refusing to overwrite existing artifacts {clashes}; pass --tag <new-name> "
            "to write a separate set"
        )
    rd = runs.new_run_dir(f"train-{name}", cfg, run_id=a.run_id)
    runs.write_json(rd / "status.json", {"state": "running", "epochs_done": 0, "epochs": a.epochs})
    enc = Encoder()
    model = enc.model
    base_weights = {k: v.clone() for k, v in model.state_dict().items()}
    bm25_s = Searcher(docs_list)
    epoch_metrics: list[dict] = []

    def on_epoch_end(epoch, curve):
        ckpt = Path("artifacts/models") / exp / f"epoch{epoch}"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(ckpt))
        model.eval()
        with torch.no_grad():
            m = evaluate_checkpoint(ckpt, f"{exp}-e{epoch}", docs_list, queries, qrels, bm25_s)
        m.update(epoch=epoch, checkpoint=str(ckpt))
        epoch_metrics.append(m)
        print(
            f"  VAL epoch {epoch}: dense nDCG@10 {m['dense']['nDCG@10']:.4f}  "
            f"E nDCG@10 {m['E_hybrid']['nDCG@10']:.4f}",
            flush=True,
        )
        runs.write_json(rd / "epoch_metrics.json", epoch_metrics)
        runs.write_json(rd / "train_curve.json", curve)
        runs.write_json(
            rd / "status.json", {"state": "running", "epochs_done": epoch, "epochs": a.epochs}
        )
        model.train()

    try:
        curve = train(
            model,
            examples,
            with_neg=with_neg,
            epochs=a.epochs,
            batch_size=a.batch_size,
            lr=a.lr,
            warmup_ratio=0.1,
            seed=a.seed,
            docs=docs,
            on_epoch_end=on_epoch_end,
        )
    except BaseException as exc:  # keep partial results; record why the run stopped
        runs.write_json(
            rd / "status.json",
            {
                "state": "interrupted",
                "epochs_done": len(epoch_metrics),
                "epochs": a.epochs,
                "reason": type(exc).__name__,
            },
        )
        raise
    changed = sum(not torch.equal(base_weights[k], v) for k, v in model.state_dict().items())
    best = max(epoch_metrics, key=lambda m: m["dense"]["nDCG@10"])
    summary = {
        "weights_changed_tensors": changed,
        "best_epoch": best["epoch"],
        "best_checkpoint": best["checkpoint"],
        "best_index": best["index_dir"],
        "best_val_dense": best["dense"],
        "best_val_E": best["E_hybrid"],
        "train_seconds_incl_eval": None,
    }
    runs.write_json(rd / "summary.json", summary)
    runs.write_json(
        rd / "status.json",
        {"state": "completed", "epochs_done": len(epoch_metrics), "epochs": a.epochs},
    )
    runs.write_json(rd / "train_curve.json", curve)
    print(json.dumps(summary, indent=1))
    print("run dir:", rd)
    return 0


def smoke(a) -> int:
    """Tiny real-model sanity check (finite loss, weights change, reload, rebuilt index)."""
    torch.set_num_threads(a.threads)
    docs_list = load_corpus(data.DATA_DIR / "corpus.jsonl")
    docs = {d.id: d for d in docs_list}
    ex = load_examples(PAIRS_PATH, docs)[:48]
    enc = Encoder(max_seq_length=128)
    model = enc.model
    before = {k: v.clone() for k, v in model.state_dict().items()}
    curve = train(
        model,
        ex,
        with_neg=True,
        epochs=1,
        batch_size=8,
        lr=2e-5,
        warmup_ratio=0.1,
        seed=42,
        docs=docs,
        on_epoch_end=lambda *_: None,
        max_steps=5,
    )
    assert all(np.isfinite(c["loss"]) for c in curve), "non-finite loss"
    changed = sum(not torch.equal(before[k], v) for k, v in model.state_dict().items())
    assert changed > 0, "weights did not change"
    model.eval()
    ckpt = Path("artifacts/models/smoke")
    model.save(str(ckpt))
    probe = ["colon cancer screening"]
    with torch.no_grad():
        live = F.normalize(model.encode(probe, convert_to_tensor=True), dim=-1).numpy()
    reloaded = Encoder(str(ckpt), max_seq_length=128).encode(probe)
    assert np.allclose(live, reloaded, atol=1e-5), "reloaded checkpoint differs from live model"
    sub = docs_list[:200]
    e2 = Encoder(str(ckpt), max_seq_length=128)
    build_index(sub, e2, Path("artifacts/index/smoke"))
    from .dense import DenseIndex

    idx = DenseIndex.load(Path("artifacts/index/smoke"), make_spec(sub, e2))
    hit = idx.search_vec(e2.encode([sub[7].full_text])[0], 1)[0][0]
    assert hit == sub[7].id, "rebuilt index did not retrieve its own document"
    out = {
        "steps": len(curve),
        "losses": [round(c["loss"], 4) for c in curve],
        "tensors_changed": changed,
        "reload_matches": True,
        "rebuilt_index_self_hit": True,
    }
    print(json.dumps(out, indent=1))
    rd = runs.new_run_dir("train-smoke", {"steps": 5, "batch": 8, "max_seq_length": 128})
    runs.write_json(rd / "sanity.json", out)
    return 0


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["smoke", "D0", "D1"])
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--tag", default="", help="suffix for artifact dirs; avoids overwriting")
    p.add_argument("--run-id", default=None, help="explicit run directory name")
    a = p.parse_args(argv)
    if a.cmd == "smoke":
        return smoke(a)
    return run_experiment(a.cmd, a.cmd == "D1", a)


if __name__ == "__main__":
    sys.exit(main())
