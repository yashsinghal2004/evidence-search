"""Deterministic, leakage-aware train/validation split of the official TRAIN queries.

Queries are linked into groups (union-find) when they have the same normalised text or share a
positive document. Whole groups go to one side, so no positive paper is shared across the
boundary. Validation is filled with seeded-shuffled groups until it holds ~15% of the queries.
The corpus is shared by design (every system retrieves from the full 5,183 documents)."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

from .tokenize import tokenize

SEED = 42
VAL_FRACTION = 0.15
NEAR_DUP_JACCARD = 0.8


def normalize_query(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s-]", "", text.lower())).strip()


def make_split(
    queries: list[dict],
    qrels: dict[str, dict[str, int]],
    seed: int = SEED,
    val_fraction: float = VAL_FRACTION,
) -> dict:
    ids = [q["id"] for q in queries]
    parent = {i: i for i in ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    first_by_text: dict[str, str] = {}
    for q in queries:
        n = normalize_query(q["text"])
        if n in first_by_text:
            union(q["id"], first_by_text[n])
        else:
            first_by_text[n] = q["id"]
    first_by_pos: dict[str, str] = {}
    for q in queries:
        for did, rel in qrels.get(q["id"], {}).items():
            if rel > 0:
                if did in first_by_pos:
                    union(q["id"], first_by_pos[did])
                else:
                    first_by_pos[did] = q["id"]

    groups: dict[str, list[str]] = {}
    for i in ids:
        groups.setdefault(find(i), []).append(i)
    keys = sorted(groups)  # sorted before shuffle => independent of input order
    random.Random(seed).shuffle(keys)

    target = round(len(ids) * val_fraction)
    val: list[str] = []
    for k in keys:
        if len(val) >= target:
            break
        if len(val) + len(groups[k]) <= target + 3:  # keep close to target
            val.extend(groups[k])
    val_set = set(val)
    train = [i for i in ids if i not in val_set]
    return {
        "seed": seed,
        "val_fraction": val_fraction,
        "train_ids": sorted(train),
        "val_ids": sorted(val),
        "n_groups": len(groups),
        "largest_group": max(len(g) for g in groups.values()),
    }


def audit_split(split: dict, queries: list[dict], qrels: dict[str, dict[str, int]]) -> dict:
    """Leakage audit. Hard failures are listed under `errors`; softer observations under `notes`."""
    text = {q["id"]: q["text"] for q in queries}
    tr, va = set(split["train_ids"]), set(split["val_ids"])
    errors: list[str] = []
    if tr & va:
        errors.append(f"{len(tr & va)} query ids in both train and val")
    if (tr | va) != set(text):
        errors.append("split does not cover exactly the official train queries")
    norm_tr = {normalize_query(text[i]) for i in tr}
    dup = [i for i in va if normalize_query(text[i]) in norm_tr]
    if dup:
        errors.append(f"{len(dup)} val queries have normalised text identical to a train query")
    pos = lambda ids: {d for i in ids for d, r in qrels.get(i, {}).items() if r > 0}  # noqa: E731
    shared_pos = pos(tr) & pos(va)
    if shared_pos:
        errors.append(f"{len(shared_pos)} positive documents shared across the boundary")

    toks = {i: set(tokenize(text[i])) for i in text}
    near = []
    for v in sorted(va):
        for t in sorted(tr):
            a, b = toks[v], toks[t]
            if a and b and len(a & b) / len(a | b) >= NEAR_DUP_JACCARD:
                near.append((v, t))
    notes = (
        [
            f"{len(near)} near-duplicate (token Jaccard >= {NEAR_DUP_JACCARD}) val/train query "
            f"pairs: {near[:5]}"
        ]
        if near
        else []
    )
    return {
        "errors": errors,
        "notes": notes,
        "n_train": len(tr),
        "n_val": len(va),
        "val_fraction_actual": round(len(va) / len(text), 4),
        "val_positive_docs": len(pos(va)),
        "train_positive_docs": len(pos(tr)),
        "near_duplicate_pairs": len(near),
        "corpus_shared_by_design": True,
    }


def save_split(split: dict, audit: dict, out_dir: Path) -> None:
    (out_dir / "split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")
    (out_dir / "split_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")


def load_split(out_dir: Path) -> dict:
    return json.loads((out_dir / "split.json").read_text(encoding="utf-8"))
