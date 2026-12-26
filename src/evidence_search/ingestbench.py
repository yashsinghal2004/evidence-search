"""Ingestion experiment driver: first build, identical rerun, small update with deletions,
interrupted build + resume, rollback, equivalence checks. One dataset per invocation, so the
peak-memory figure belongs to that dataset only.

    python -m evidence_search.ingestbench --name scifact --source artifacts/data/scifact/corpus.jsonl --encoder minilm
    python -m evidence_search.ingestbench --name quora10k --source artifacts/ingest/_sources/quora_100000.jsonl --limit 10000 --label index-only

Labels: `index-only` means the corpus is used to time and verify ingestion, with no relevance
claim. The `hash` encoder is a synthetic plumbing fixture, never a retrieval-quality result."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np

from . import ingest, runs


def _read(path: Path, limit: int) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def _write(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def _du(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 2**20


def make_update(rows: list[dict], frac: float = 0.01):
    """Delete 1%, edit 1%, add 1%: deterministic, by position."""
    step = max(2, int(1 / frac))
    delete = {r["id"] for r in rows[::step]}
    edit = {r["id"] for r in rows[step // 2 :: step]} - delete
    out = []
    for r in rows:
        if r["id"] in delete:
            continue
        if r["id"] in edit:
            r = {**r, "text": r["text"] + " (revised wording for the update test)"}
        out.append(r)
    adds = [
        {
            "id": f"added-{k:06d}",
            "title": "Synthetic added document",
            "text": f"Synthetic added document number {k} about topic {k % 17}.",
        }
        for k in range(len(delete))
    ]
    return out + adds, {"deleted": len(delete), "edited": len(edit), "added": len(adds)}


def _probe(ns: Path, enc, queries: list[str]) -> list[list[str]]:
    idx = ingest.ActiveIndex.open(ns)
    return [[i for i, _ in idx.search_vec(enc.encode([q])[0], 5)] for q in queries]


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--encoder", choices=("minilm", "hash"), default="minilm")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--label", default="")
    ap.add_argument(
        "--invalidate-check",
        action="store_true",
        help="also rebuild with a changed preprocessing config",
    )
    a = ap.parse_args(argv)
    enc = ingest.MiniLMEncoder(a.batch_size) if a.encoder == "minilm" else ingest.HashEncoder()
    rows = _read(Path(a.source), a.limit)
    cfg = {
        "kind": "ingest-benchmark",
        "name": a.name,
        "source": a.source,
        "n_docs_requested": a.limit or "all",
        "n_docs_actual": len(rows),
        "encoder": enc.revision,
        "encoder_kind": enc.kind,
        "batch_size": a.batch_size,
        "label": a.label or ("synthetic encoder" if a.encoder == "hash" else ""),
    }
    d = runs.new_run_dir("ingest-benchmark", cfg)
    work = ingest.ROOT / f"bench-{a.name}-{int(time.time())}"
    work.mkdir(parents=True)
    src1, src2 = work / "v1.jsonl", work / "v2.jsonl"
    _write(src1, rows)
    rows2, delta = make_update(rows)
    _write(src2, rows2)
    ns = work / "ns"
    out: dict = {"update_delta_planned": delta}
    probes = [r["text"][:80] for r in rows[:: max(1, len(rows) // 20)]][:20]

    def step(name, rep):
        rep = {
            k: rep[k]
            for k in (
                "version",
                "n_docs",
                "published",
                "stats",
                "elapsed_s",
                "embed_s",
                "docs_per_s",
                "peak_rss_mib",
                "resumed",
                "delta_vs_previous",
                "rebuild_s",
                "quarantine_reasons",
            )
            if k in rep
        }
        out[name] = rep
        print(
            name,
            json.dumps({k: rep.get(k) for k in ("n_docs", "elapsed_s", "docs_per_s")}),
            flush=True,
        )

    kw = {"batch_size": a.batch_size, "allow_unapproved": True, "source_name": a.name}
    step("first_build", ingest.build(src1, ns, enc, **kw))
    v1 = ingest.read_active(ns)["version"]
    out["disk_mib_after_first"] = _du(ns)
    before = _probe(ns, enc, probes)
    enc.texts_encoded = 0
    step("identical_rerun", ingest.build(src1, ns, enc, **kw))
    out["identical_rerun"]["new_embedding_calls"] = enc.texts_encoded
    # interrupted update: stop halfway, prove the live index did not move
    n_batches = math.ceil(len(rows2) / a.batch_size)
    try:
        ingest.build(src2, ns, enc, interrupt_after_batches=max(1, n_batches // 2), **kw)
        out["interrupted_build"] = {"error": "did not interrupt"}
    except ingest.BuildInterrupted:
        out["interrupted_build"] = {
            "live_version_unchanged": ingest.read_active(ns)["version"] == v1,
            "live_results_unchanged": _probe(ns, enc, probes) == before,
        }
    enc.texts_encoded = 0
    r = ingest.build(src2, ns, enc, **kw)
    step("resume_and_update", r)
    out["resume_and_update"]["texts_embedded_after_resume"] = enc.texts_encoded
    v2 = ingest.read_active(ns)["version"]
    # equivalence: ids vs an independent parse of the source, and sampled vectors recomputed fresh
    idx = ingest.ActiveIndex.open(ns)
    expected = sorted(r_["id"] for r_ in rows2)
    rng = np.random.default_rng(0)
    pick = rng.choice(len(idx.ids), size=min(200, len(idx.ids)), replace=False)
    by_id = {r_["id"]: r_ for r_ in rows2}
    fresh = enc.encode(
        [ingest.doc_text(by_id[idx.ids[i]]["title"], by_id[idx.ids[i]]["text"]) for i in pick]
    )
    cos = np.einsum("ij,ij->i", fresh, np.asarray(idx.vecs)[pick])
    out["equivalence_vs_clean"] = {
        "ids_match_independent_parse": idx.ids == expected,
        "no_duplicate_ids": len(set(idx.ids)) == len(idx.ids),
        "deleted_ids_absent": all(
            i not in set(idx.ids) for i in {r_["id"] for r_ in rows[:: max(2, 100)]}
        ),
        "sampled_vectors_checked": int(len(pick)),
        "min_cosine_to_fresh_encoding": float(cos.min()),
    }
    out["delta_applied"] = idx.manifest["delta_vs_previous"]
    ingest.rollback(ns)
    out["rollback"] = {
        "active_is_v1": ingest.read_active(ns)["version"] == v1,
        "results_equal_to_before_update": _probe(ns, enc, probes) == before,
    }
    ingest.switch_active(ns, v2)
    if a.invalidate_check and a.encoder == "minilm":
        enc2 = ingest.MiniLMEncoder(
            a.batch_size, max_seq_length=128
        )  # different preprocessing => new key
        r2 = ingest.build(src2, ns, enc2, activate=False, **kw)
        out["encoder_change_invalidation"] = {
            "old_key": ingest.enc_key(enc),
            "new_key": ingest.enc_key(enc2),
            "vectors_recomputed": r2["stats"]["vectors_computed"],
            "n_docs": r2["n_docs"],
            "new_version_published_not_activated": r2["published"]
            and ingest.read_active(ns)["version"] == v2,
        }
    out["disk_mib_final"] = _du(ns)
    out["store_vectors"] = ingest.VectorStore(ns / "vectors.sqlite").count()
    env = runs.environment()
    out["hardware"] = {
        "processor": env["processor"],
        "platform": env["platform"],
        "device": env["device"],
        "torch_threads": env["torch_threads"],
    }
    runs.write_json(d / "results.json", out)
    (d / "report.md").write_text(render(cfg, out), encoding="utf-8")
    shutil.rmtree(work / "v1.jsonl", ignore_errors=True)
    print(d)
    return d


def render(cfg: dict, o: dict) -> str:
    f = o["first_build"]
    u = o["resume_and_update"]
    r = o["identical_rerun"]
    L = [
        f"# Ingestion benchmark: {cfg['name']}",
        "",
        f"{cfg['n_docs_actual']} documents from `{cfg['source']}`, encoder `{cfg['encoder']}` ({cfg['encoder_kind']}), batch {cfg['batch_size']}. {cfg['label']}",
        f"Hardware: {o['hardware']['processor']}, {o['hardware']['platform']}, device {o['hardware']['device']}, torch threads {o['hardware']['torch_threads']}.",
        "",
        "| Step | Docs | Elapsed s | Docs/s | Vectors recomputed | Vectors reused | Peak RSS MiB (process so far) |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, s in (
        ("first build", f),
        ("identical rerun", r),
        ("update with deletions (after interrupt + resume)", u),
    ):
        st = s["stats"]
        L.append(
            f"| {name} | {s['n_docs']} | {s['elapsed_s']:.1f} | {s['docs_per_s']:.0f} | {st['vectors_computed']} | {st['vectors_reused']} | {s['peak_rss_mib']:.0f} |"
        )
    L += [
        "",
        f"* Identical rerun: **{r['new_embedding_calls']}** new embedding calls, published a new version: {r['published']}.",
        f"* Update: delta applied {o['delta_applied']}; matrix rebuild from cached vectors took {u.get('rebuild_s', 0):.2f} s (full rebuild, not incremental).",
        f"* Interrupted halfway: {o['interrupted_build']}.",
        f"* After resume only {u['stats']['vectors_computed']} vectors were computed in total across the resumed run.",
        f"* Equivalence: {o['equivalence_vs_clean']}.",
        f"* Rollback: {o['rollback']}.",
        *(
            [f"* Encoder-change invalidation: {o['encoder_change_invalidation']}."]
            if "encoder_change_invalidation" in o
            else []
        ),
        f"* Disk: {o['disk_mib_after_first']:.1f} MiB after the first build, {o['disk_mib_final']:.1f} MiB after the update (two versions plus the vector store).",
        "",
        "Which steps are incremental: embeddings (reused by content hash plus encoder key). Which are not: reading and validating the whole source, and assembling the matrix.",
    ]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
