"""SciFact data build + validation. Development code only ever touches TRAIN labels.

Official TEST qrels are read in exactly one place: `final_eval.py` (Phase 7). Test *queries*
(text only) are exported here because the final evaluator and benchmarking need them."""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

DATA_DIR = Path("artifacts/data/scifact")
EXPECTED = {"docs": 5183, "train_queries": 809, "test_queries": 300}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_jsonl(path: Path, rows) -> int:
    n = 0
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            n += 1
    return n


def build(out_dir: Path = DATA_DIR) -> dict:
    import ir_datasets

    out_dir.mkdir(parents=True, exist_ok=True)
    train = ir_datasets.load("beir/scifact/train")
    test = ir_datasets.load("beir/scifact/test")

    n_docs = _write_jsonl(
        out_dir / "corpus.jsonl",
        ({"id": d.doc_id, "title": d.title, "text": d.text} for d in train.docs_iter()),
    )
    n_tq = _write_jsonl(
        out_dir / "train_queries.jsonl",
        ({"id": q.query_id, "text": q.text} for q in train.queries_iter()),
    )
    with open(out_dir / "train_qrels.tsv", "w", encoding="utf-8", newline="\n") as fh:
        for r in train.qrels_iter():
            fh.write(f"{r.query_id}\t{r.doc_id}\t{r.relevance}\n")
    n_teq = _write_jsonl(
        out_dir / "test_queries.jsonl",
        ({"id": q.query_id, "text": q.text} for q in test.queries_iter()),
    )
    import ir_datasets as _ird

    manifest = {
        "dataset": "beir/scifact (train + test queries; test qrels NOT exported)",
        "ir_datasets_version": _ird.__version__,
        "python": platform.python_version(),
        "counts": {"docs": n_docs, "train_queries": n_tq, "test_queries": n_teq},
        "sha256": {
            f: sha256_file(out_dir / f)
            for f in (
                "corpus.jsonl",
                "train_queries.jsonl",
                "train_qrels.tsv",
                "test_queries.jsonl",
            )
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def validate(data_dir: Path = DATA_DIR) -> list[str]:
    """Return a list of problems (empty == valid). Re-hashes files against the manifest."""
    problems: list[str] = []
    mpath = data_dir / "manifest.json"
    if not mpath.exists():
        return [f"{mpath} missing: run `python tasks.py data`"]
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    for name, digest in manifest["sha256"].items():
        if not (data_dir / name).exists():
            problems.append(f"{name} missing")
        elif sha256_file(data_dir / name) != digest:
            problems.append(f"{name}: sha256 differs from manifest (corrupt or edited)")
    if problems:
        return problems

    docs = _read_jsonl(data_dir / "corpus.jsonl")
    tq = _read_jsonl(data_dir / "train_queries.jsonl")
    teq = _read_jsonl(data_dir / "test_queries.jsonl")
    got = {"docs": len(docs), "train_queries": len(tq), "test_queries": len(teq)}
    for key, want in EXPECTED.items():
        if got[key] != want:
            problems.append(f"{key}: expected {want}, found {got[key]}")

    doc_ids = [d["id"] for d in docs]
    if len(set(doc_ids)) != len(doc_ids):
        problems.append("duplicate document ids")
    if any(not isinstance(i, str) or not i for i in doc_ids):
        problems.append("non-string/empty document id")
    empty_text = sum(1 for d in docs if not d["text"].strip())
    if empty_text:
        problems.append(f"{empty_text} documents have empty abstract text")
    empty_title = sum(1 for d in docs if not d["title"].strip())
    if empty_title:
        problems.append(f"{empty_title} documents have empty titles")

    for label, qs in (("train", tq), ("test", teq)):
        ids = [q["id"] for q in qs]
        if len(set(ids)) != len(ids):
            problems.append(f"duplicate {label} query ids")
        if any(not q["text"].strip() for q in qs):
            problems.append(f"blank {label} query text")
    if {q["id"] for q in tq} & {q["id"] for q in teq}:
        problems.append("train and test query ids overlap")

    from .corpus import load_qrels

    qrels = load_qrels(data_dir / "train_qrels.tsv")
    doc_set, tq_ids = set(doc_ids), {q["id"] for q in tq}
    bad_q = sorted(set(qrels) - tq_ids)
    if bad_q:
        problems.append(f"qrels reference unknown queries: {bad_q[:5]}")
    bad_d = sorted({d for m in qrels.values() for d in m} - doc_set)
    if bad_d:
        problems.append(f"qrels reference unknown documents: {bad_d[:5]}")
    unjudged = sorted(tq_ids - set(qrels))
    if unjudged:
        problems.append(f"{len(unjudged)} train queries have no judgments: {unjudged[:5]}")
    return problems
