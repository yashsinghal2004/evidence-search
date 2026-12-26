"""Incremental ingestion and recovery experiment (separate namespace under artifacts/ingest/).

    python -m evidence_search.ingest build --source scifact --ns scifact-minilm --encoder minilm
    python -m evidence_search.ingest status --ns scifact-minilm
    python -m evidence_search.ingest rollback --ns scifact-minilm

What is incremental: validation and hashing read the whole source every time; EMBEDDING is
incremental (reused by content hash + encoder key); the matrix is rebuilt in full from cached
vectors and published as a new immutable version. The active pointer switches atomically; the
previous version stays for rollback. This does not touch the retrieval indexes under
artifacts/index/ or the historical FAISS scale experiment (which measures index speed only)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path("artifacts/ingest")
SOURCES_FILE = Path("configs/ingest_sources.json")
MAX_ID, MAX_TEXT = 128, 20_000


class BuildInterrupted(RuntimeError):
    """Raised by the test/drill hook after N committed batches."""


class ValidationFailed(RuntimeError):
    pass


class SourceNotApproved(RuntimeError):
    pass


class IndexCorrupt(RuntimeError):
    pass


# ----------------------------------------------------------------------------- encoders
class HashEncoder:
    """Deterministic character-trigram hashing encoder. SYNTHETIC: for CI and plumbing tests,
    never a relevance claim. `texts_encoded` counts embedding work for the no-recompute proofs."""

    kind, revision = "synthetic-hash", "hash-trigram-v1"

    def __init__(self, dim: int = 64, salt: str = ""):
        self.dim, self.salt = dim, salt
        self.preprocessing = {"dim": dim, "lower": True, "salt": salt}
        self.texts_encoded = 0

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, t in enumerate(texts):
            t = f" {t.lower()} "
            for j in range(len(t) - 2):
                out[i, zlib.crc32((self.salt + t[j : j + 3]).encode()) % self.dim] += 1.0
        self.texts_encoded += len(texts)
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(n, 1e-9)


class MiniLMEncoder:
    """The pinned all-MiniLM-L6-v2 from models/ (revision read from configs/models.lock.json)."""

    kind = "real-model"

    def __init__(self, batch_size: int = 64, max_seq_length: int = 256):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from sentence_transformers import SentenceTransformer

        lock = json.loads(Path("configs/models.lock.json").read_text(encoding="utf-8"))
        rev = next(m["revision"] for m in lock["models"] if m["name"] == "all-MiniLM-L6-v2")
        self.revision = f"all-MiniLM-L6-v2@{rev}"
        self.preprocessing = {
            "max_seq_length": max_seq_length,
            "normalize": True,
            "text": "title. text",
        }
        self.model = SentenceTransformer("models/all-MiniLM-L6-v2", device="cpu")
        self.model.max_seq_length = max_seq_length
        self.batch_size = batch_size
        self.texts_encoded = 0

    def encode(self, texts: list[str]) -> np.ndarray:
        self.texts_encoded += len(texts)
        return self.model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False
        ).astype("float32")


def enc_key(enc) -> str:
    blob = json.dumps({"rev": enc.revision, "pre": enc.preprocessing}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def peak_rss_mib() -> float | None:
    try:
        import psutil

        mi = psutil.Process().memory_info()
        return getattr(mi, "peak_wset", mi.rss) / 2**20
    except Exception:
        return None


# ----------------------------------------------------------------------------- helpers
def _replace(src: Path, dst: Path, attempts: int = 8) -> None:
    """os.replace with a short retry: on Windows a scanner or indexer can briefly hold the
    destination open and make the rename fail with PermissionError (seen once in a long run)."""
    for i in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(0.05 * (i + 1))


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    _replace(tmp, path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def content_hash(title: str, text: str) -> str:
    return hashlib.sha256(f"{title}\x00{text}".encode()).hexdigest()


def doc_text(title: str, text: str) -> str:
    return f"{title}. {text}" if title else text


class VectorStore:
    """Embeddings keyed by (content hash, encoder key): the unit of reuse."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute(
            "create table if not exists vec(h text, k text, dim int, v blob, primary key(h, k))"
        )
        self.db.commit()

    def get_many(self, hashes: list[str], key: str) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for i in range(0, len(hashes), 500):
            chunk = hashes[i : i + 500]
            q = ",".join("?" * len(chunk))
            for h, v in self.db.execute(
                f"select h, v from vec where k=? and h in ({q})", [key, *chunk]
            ):
                out[h] = np.frombuffer(v, dtype="float32")
        return out

    def put_many(self, items: dict[str, np.ndarray], key: str) -> None:
        self.db.executemany(
            "insert or replace into vec values(?,?,?,?)",
            [(h, key, int(v.shape[0]), v.astype("float32").tobytes()) for h, v in items.items()],
        )
        self.db.commit()

    def count(self, key: str | None = None) -> int:
        if key:
            return self.db.execute("select count(*) from vec where k=?", [key]).fetchone()[0]
        return self.db.execute("select count(*) from vec").fetchone()[0]

    def close(self) -> None:
        self.db.close()


# ----------------------------------------------------------------------------- row validation
def validate_row(raw: bytes):
    """Returns (row, None) or (None, reason). Never raises on bad input."""
    try:
        row = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        return None, "malformed_json"
    if not isinstance(row, dict):
        return None, "not_an_object"
    did, title, text = row.get("id"), row.get("title", ""), row.get("text")
    if (
        not isinstance(did, str)
        or not did.strip()
        or len(did) > MAX_ID
        or any(ord(c) < 32 for c in did)
    ):
        return None, "bad_id"
    if not isinstance(title, str) or not isinstance(text, str):
        return None, "bad_field_type"
    if not text.strip():
        return None, "empty_text"
    if len(text) > MAX_TEXT or len(title) > 1000:
        return None, "too_long"
    return {"id": did, "title": title, "text": text}, None


# ----------------------------------------------------------------------------- build
def build(
    source: Path,
    ns: Path,
    encoder,
    *,
    source_name: str = "adhoc",
    approved: dict | None = None,
    allow_unapproved: bool = False,
    batch_size: int = 64,
    activate: bool = True,
    interrupt_after_batches: int | None = None,
    smoke_samples: int = 20,
) -> dict:
    """Ingest `source` (JSONL: id, title, text) into namespace `ns`; returns a build report."""
    t0 = time.perf_counter()
    ns.mkdir(parents=True, exist_ok=True)
    src_sha = sha256_file(source)
    key = enc_key(encoder)
    # 1. only approved snapshots may become a version
    if approved is not None:
        want = (approved.get(source_name) or {}).get("sha256")
        if want != src_sha:
            q = ns / "quarantined_sources"
            q.mkdir(exist_ok=True)
            _atomic_write(
                q / f"{src_sha[:16]}.json",
                json.dumps(
                    {
                        "source": source_name,
                        "sha256": src_sha,
                        "approved_sha256": want,
                        "ts": time.time(),
                    }
                ),
            )
            raise SourceNotApproved(
                f"{source_name}: sha256 {src_sha[:12]} is not the approved {str(want)[:12]}"
            )
    elif not allow_unapproved:
        raise SourceNotApproved(
            "no approved manifest supplied (pass allow_unapproved only for benchmarks)"
        )

    store = VectorStore(ns / "vectors.sqlite")
    bdir = ns / "building" / f"{src_sha[:12]}-{key[:8]}"
    bdir.mkdir(parents=True, exist_ok=True)
    ck_path, docs_path = bdir / "checkpoint.json", bdir / "docs.jsonl"
    ck = (
        json.loads(ck_path.read_text())
        if ck_path.exists()
        else {"offset": 0, "docs_bytes": 0, "stats": {}}
    )
    resumed = ck["offset"] > 0
    with open(docs_path, "ab") as fh:  # drop a half-written tail from a crash
        fh.truncate(ck["docs_bytes"])
    stats = {
        k: ck["stats"].get(k, 0)
        for k in (
            "rows_read",
            "accepted",
            "quarantined",
            "duplicate_identical",
            "conflicting_duplicates",
        )
    }
    stats.update(vectors_computed=0, vectors_reused=0, encode_batches=0, batches_committed=0)
    seen: dict[str, str] = {}
    if resumed:
        for line in docs_path.read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            seen[d["id"]] = d["h"]
    qpath = ns / "quarantine" / f"{src_sha[:12]}-{key[:8]}.jsonl"
    qpath.parent.mkdir(exist_ok=True)
    quarantine_reasons: dict[str, int] = {}

    t_embed = 0.0
    batch: list[dict] = []

    def flush(offset: int) -> None:
        nonlocal t_embed
        if not batch:
            return
        hashes = [d["h"] for d in batch]
        have = store.get_many(sorted(set(hashes)), key)
        todo = [d for d in batch if d["h"] not in have]
        uniq = {d["h"]: d for d in todo}
        stats["vectors_reused"] += len(batch) - len(uniq)
        if uniq:
            t = time.perf_counter()
            vecs = encoder.encode([doc_text(d["title"], d["text"]) for d in uniq.values()])
            t_embed += time.perf_counter() - t
            stats["encode_batches"] += 1
            store.put_many(dict(zip(uniq, vecs, strict=True)), key)
            stats["vectors_computed"] += len(uniq)
        with open(docs_path, "ab") as fh:
            for d in batch:
                fh.write((json.dumps({"id": d["id"], "h": d["h"]}) + "\n").encode())
            fh.flush()
            os.fsync(fh.fileno())
            size = fh.tell()
        ck.update(
            offset=offset,
            docs_bytes=size,
            stats={
                k: stats[k]
                for k in (
                    "rows_read",
                    "accepted",
                    "quarantined",
                    "duplicate_identical",
                    "conflicting_duplicates",
                )
            },
        )
        _atomic_write(ck_path, json.dumps(ck))
        stats["batches_committed"] += 1
        batch.clear()
        if (
            interrupt_after_batches is not None
            and stats["batches_committed"] >= interrupt_after_batches
        ):
            raise BuildInterrupted(f"interrupted after {stats['batches_committed']} batches")

    qfh = open(qpath, "ab")
    try:
        with open(source, "rb") as fh:
            fh.seek(ck["offset"])
            while True:
                raw = fh.readline()
                if not raw:
                    break
                if not raw.strip():
                    continue
                stats["rows_read"] += 1
                row, why = validate_row(raw)
                if row is not None:
                    h = content_hash(row["title"], row["text"])
                    if row["id"] in seen:
                        if seen[row["id"]] == h:
                            stats["duplicate_identical"] += 1
                            why = "duplicate_identical"
                        else:
                            stats["conflicting_duplicates"] += 1
                            why = "conflicting_duplicate_id"
                        row = None
                if row is None:
                    quarantine_reasons[why] = quarantine_reasons.get(why, 0) + 1
                    if why != "duplicate_identical":
                        stats["quarantined"] += 1
                        qfh.write(
                            json.dumps(
                                {"line_hash": hashlib.sha256(raw).hexdigest()[:16], "reason": why}
                            ).encode()
                            + b"\n"
                        )
                    continue
                seen[row["id"]] = h
                stats["accepted"] += 1
                batch.append({"id": row["id"], "h": h, "title": row["title"], "text": row["text"]})
                if len(batch) >= batch_size:
                    flush(fh.tell())
            flush(fh.tell())
    finally:
        qfh.close()

    # 2. publish: validate first, then write an immutable version, then (optionally) switch
    ids = sorted(seen)
    if not ids:
        store.close()
        raise ValidationFailed("no valid documents")
    docs_hash = hashlib.sha256("\n".join(f"{i}\x00{seen[i]}" for i in ids).encode()).hexdigest()
    version = f"{docs_hash[:12]}-{key[:8]}"
    vdir = ns / "versions" / version
    report = {
        "version": version,
        "source": source_name,
        "source_sha256": src_sha,
        "n_docs": len(ids),
        "encoder": {
            "revision": encoder.revision,
            "kind": getattr(encoder, "kind", "?"),
            "key": key,
        },
        "batch_size": batch_size,
        "resumed": resumed,
        "stats": stats,
        "quarantine_reasons": quarantine_reasons,
    }
    prev = read_active(ns)
    if vdir.exists():  # identical content + encoder: nothing new to publish
        report["published"] = False
        report["note"] = "version already exists (identical content and encoder)"
    else:
        t = time.perf_counter()
        hashes = [seen[i] for i in ids]
        mat = None
        for s in range(0, len(ids), 2000):
            got = store.get_many(hashes[s : s + 2000], key)
            if len(set(hashes[s : s + 2000])) != len(got):
                raise ValidationFailed("missing vectors for some documents")
            rows = np.stack([got[h] for h in hashes[s : s + 2000]])
            if mat is None:
                mat = np.empty((len(ids), rows.shape[1]), dtype="float32")
            mat[s : s + len(rows)] = rows
        _validate(ids, mat, encoder, key, smoke_samples)
        tmp = ns / "versions" / (version + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        np.save(tmp / "vectors.npy", mat)
        _atomic_write(tmp / "ids.json", json.dumps(ids))
        prev_ids = (
            set(json.loads((ns / "versions" / prev["version"] / "ids.json").read_text()))
            if prev
            else set()
        )
        prev_h = _prev_hashes(ns, prev)
        added = sum(1 for i in ids if i not in prev_ids)
        deleted = len(prev_ids - set(ids))
        edited = sum(1 for i in ids if i in prev_ids and prev_h.get(i) != seen[i])
        manifest = {
            "schema": "ingest-1",
            "version": version,
            "n_docs": len(ids),
            "dim": int(mat.shape[1]),
            "source": source_name,
            "source_sha256": src_sha,
            "source_path": str(source),
            "encoder": report["encoder"],
            "vectors_sha256": sha256_file(tmp / "vectors.npy"),
            "ids_sha256": hashlib.sha256((tmp / "ids.json").read_bytes()).hexdigest(),
            "docs_hash": docs_hash,
            "delta_vs_previous": {"added": added, "edited": edited, "deleted": deleted},
            "quarantined_rows": stats["quarantined"],
            "built_ts": time.time(),
        }
        _atomic_write(tmp / "manifest.json", json.dumps(manifest, indent=2))
        _atomic_write(tmp / "doc_hashes.json", json.dumps(seen))
        _replace(tmp, vdir)
        report.update(
            published=True,
            delta_vs_previous=manifest["delta_vs_previous"],
            rebuild_s=time.perf_counter() - t,
        )
    if activate and (report["published"] or not prev or prev["version"] != version):
        switch_active(ns, version)
        report["activated"] = True
    shutil.rmtree(bdir, ignore_errors=True)  # finished: the checkpoint is no longer needed
    store.close()
    report["elapsed_s"] = time.perf_counter() - t0
    report["embed_s"] = t_embed
    report["docs_per_s"] = len(ids) / report["elapsed_s"] if report["elapsed_s"] else None
    report["peak_rss_mib"] = peak_rss_mib()
    return report


def _prev_hashes(ns: Path, prev: dict | None) -> dict:
    if not prev:
        return {}
    p = ns / "versions" / prev["version"] / "doc_hashes.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _validate(ids, mat, encoder, key, samples) -> None:
    if len(set(ids)) != len(ids):
        raise ValidationFailed("duplicate ids")
    if mat is None or mat.shape[0] != len(ids):
        raise ValidationFailed("vector/id count mismatch")
    if not np.isfinite(mat).all():
        raise ValidationFailed("non-finite vectors")
    if enc_key(encoder) != key:
        raise ValidationFailed("encoder pin changed during build")
    rng = np.random.default_rng(0)
    pick = rng.choice(len(ids), size=min(samples, len(ids)), replace=False)
    for i in pick:  # retrieval smoke: a document's own vector must retrieve itself at rank 1
        scores = mat @ mat[i]
        top = np.flatnonzero(scores >= scores.max() - 1e-6)
        if i not in top:
            raise ValidationFailed(f"retrieval smoke failed for {ids[i]}")


# ----------------------------------------------------------------------------- active pointer
def read_active(ns: Path) -> dict | None:
    p = ns / "active.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def switch_active(ns: Path, version: str) -> dict:
    """Atomic switch; the previously active version is recorded for rollback."""
    if not (ns / "versions" / version / "manifest.json").exists():
        raise ValidationFailed(f"unknown version {version}")
    cur = read_active(ns)
    new = {
        "version": version,
        "previous": cur["version"]
        if cur and cur["version"] != version
        else (cur or {}).get("previous"),
        "switched_ts": time.time(),
    }
    _atomic_write(ns / "active.json", json.dumps(new))
    return new


def rollback(ns: Path) -> dict:
    cur = read_active(ns)
    if not cur or not cur.get("previous"):
        raise ValidationFailed("no previous version to roll back to")
    ActiveIndex.open_version(ns, cur["previous"])  # verifies integrity BEFORE switching
    new = {
        "version": cur["previous"],
        "previous": cur["version"],
        "switched_ts": time.time(),
        "rolled_back": True,
    }
    _atomic_write(ns / "active.json", json.dumps(new))
    return new


class ActiveIndex:
    """One immutable index generation. An answer pins `version` for its whole lifetime."""

    def __init__(self, version, ids, vecs, manifest):
        self.version, self.ids, self.vecs, self.manifest = version, ids, vecs, manifest

    @classmethod
    def open_version(cls, ns: Path, version: str) -> ActiveIndex:
        vdir = ns / "versions" / version
        m = json.loads((vdir / "manifest.json").read_text(encoding="utf-8"))
        if sha256_file(vdir / "vectors.npy") != m["vectors_sha256"]:
            raise IndexCorrupt(f"{version}: vectors.npy does not match its manifest")
        ids = json.loads((vdir / "ids.json").read_text(encoding="utf-8"))
        if hashlib.sha256((vdir / "ids.json").read_bytes()).hexdigest() != m["ids_sha256"]:
            raise IndexCorrupt(f"{version}: ids.json does not match its manifest")
        vecs = np.load(vdir / "vectors.npy", mmap_mode="r")
        if len(ids) != vecs.shape[0]:
            raise IndexCorrupt(f"{version}: id/vector count mismatch")
        return cls(version, ids, vecs, m)

    @classmethod
    def open(cls, ns: Path) -> ActiveIndex:
        a = read_active(ns)
        if not a:
            raise IndexCorrupt("no active version")
        return cls.open_version(ns, a["version"])

    def search_vec(self, qv: np.ndarray, k: int = 10) -> list[tuple[str, float]]:
        s = np.asarray(self.vecs) @ qv
        top = np.argsort(-s)[:k]
        return [(self.ids[i], float(s[i])) for i in top]


# ----------------------------------------------------------------------------- CLI
def _sources() -> dict:
    return json.loads(SOURCES_FILE.read_text(encoding="utf-8"))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="evidence_search.ingest")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--source", required=True, help="a name from configs/ingest_sources.json")
    b.add_argument("--ns", required=True)
    b.add_argument("--encoder", choices=("minilm", "hash"), default="minilm")
    b.add_argument("--batch-size", type=int, default=64)
    b.add_argument("--no-activate", action="store_true")
    b.add_argument("--allow-unapproved", action="store_true", help="benchmark use only")
    b.add_argument(
        "--limit",
        type=int,
        default=0,
        help="use only the first N rows (writes a derived source file)",
    )
    for n in ("status", "rollback"):
        s = sub.add_parser(n)
        s.add_argument("--ns", required=True)
    a = ap.parse_args(argv)
    ns = ROOT / a.ns
    if a.cmd == "status":
        print(json.dumps(read_active(ns), indent=2))
        return
    if a.cmd == "rollback":
        print(json.dumps(rollback(ns), indent=2))
        return
    cfg = _sources()
    if a.source not in cfg["sources"]:
        raise SystemExit(
            f"source {a.source!r} is not configured; allowed: {sorted(cfg['sources'])}"
        )
    path = Path(cfg["sources"][a.source])
    if a.limit:
        lim = ROOT / "_sources" / f"{a.source}_first{a.limit}.jsonl"
        lim.parent.mkdir(parents=True, exist_ok=True)
        with open(path, encoding="utf-8") as fh, open(lim, "w", encoding="utf-8") as out:
            for i, line in enumerate(fh):
                if i >= a.limit:
                    break
                out.write(line)
        path = lim
    approved = None
    ap_path = Path(cfg.get("approved_manifest", ""))
    if ap_path.is_file():
        approved = json.loads(ap_path.read_text(encoding="utf-8"))
    enc = MiniLMEncoder(a.batch_size) if a.encoder == "minilm" else HashEncoder()
    rep = build(
        path,
        ns,
        enc,
        source_name=a.source,
        approved=approved if not a.limit else None,
        allow_unapproved=a.allow_unapproved or bool(a.limit),
        batch_size=a.batch_size,
        activate=not a.no_activate,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
