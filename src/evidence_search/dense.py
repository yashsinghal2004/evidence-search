"""Dense retrieval: exact inner product over a contiguous float32 matrix of unit vectors,
with a manifest that makes stale or mismatched indexes impossible to load silently."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .resolve import posix
from .types import Document

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class StaleIndexError(RuntimeError):
    pass


def corpus_fingerprint(docs: list[Document]) -> str:
    h = hashlib.sha256()
    for d in docs:
        h.update(json.dumps([d.id, d.title, d.text], ensure_ascii=False).encode())
    return h.hexdigest()


@dataclass(frozen=True)
class IndexSpec:
    """Everything that determines the vectors. Any difference => the cache is invalid."""

    corpus_sha256: str
    model: str  # hub name or local checkpoint path
    model_revision: str  # commit hash, or sha256 of checkpoint weights
    doc_format: str = "title. text"
    pooling: str = "model-native"
    max_seq_length: int = 256
    precision: str = "float32"
    normalized: bool = True


def doc_text(d: Document) -> str:
    return d.full_text


class Encoder:
    def __init__(self, model: str = DEFAULT_MODEL, max_seq_length: int | None = None):
        from sentence_transformers import SentenceTransformer

        self.name = model
        # Prefer a pinned local copy (models/<name>, git-ignored) over a hub download.
        local = Path("models") / model.split("/")[-1]
        self._pinned = (
            (local / "REVISION").read_text().strip() if (local / "REVISION").exists() else None
        )
        self.model = SentenceTransformer(str(local) if self._pinned else model, device="cpu")
        if max_seq_length:
            self.model.max_seq_length = max_seq_length
        self.max_seq_length = self.model.max_seq_length
        dim_fn = (
            getattr(self.model, "get_embedding_dimension", None)
            or self.model.get_sentence_embedding_dimension
        )
        self.dim = dim_fn()

    @property
    def revision(self) -> str:
        if self._pinned:
            return self._pinned
        p = Path(self.name)
        if p.exists():  # local checkpoint: hash its weight files
            h = hashlib.sha256()
            for f in sorted(p.rglob("*.safetensors")) + sorted(p.rglob("pytorch_model.bin")):
                h.update(f.read_bytes())
            return "sha256:" + h.hexdigest()[:16]
        return str(getattr(self.model[0].auto_model.config, "_commit_hash", None) or "unknown")

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        v = self.model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.ascontiguousarray(v, dtype=np.float32)

    def truncated_fraction(self, texts: list[str]) -> float:
        tok = self.model.tokenizer
        enc = tok(texts, add_special_tokens=True, truncation=False)["input_ids"]
        return float(np.mean([len(x) > self.max_seq_length for x in enc]))


def make_spec(docs: list[Document], enc: Encoder) -> IndexSpec:
    return IndexSpec(
        corpus_sha256=corpus_fingerprint(docs),
        model=enc.name,
        model_revision=enc.revision,
        max_seq_length=enc.max_seq_length,
    )


def build_index(
    docs: list[Document],
    enc: Encoder,
    out_dir: Path,
    batch_size: int = 32,
    overwrite: bool = False,
) -> dict:
    """Encode and write atomically (temp dir -> rename). Never replaces an existing index unless
    `overwrite=True`: indexes are experiment artifacts."""
    if out_dir.exists() and not overwrite:
        raise FileExistsError(
            f"index {out_dir} exists; choose another --index-dir or pass --overwrite"
        )
    texts = [doc_text(d) for d in docs]
    vecs = enc.encode(texts, batch_size)
    if vecs.shape != (len(docs), enc.dim):
        raise RuntimeError(f"unexpected embedding shape {vecs.shape}")
    norms = np.linalg.norm(vecs, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-4):
        raise RuntimeError("embeddings are not unit-norm")
    manifest = {
        "spec": asdict(make_spec(docs, enc)),
        "n_docs": len(docs),
        "dim": enc.dim,
        "truncated_fraction": enc.truncated_fraction(texts),
        "doc_ids_sha256": hashlib.sha256("\n".join(d.id for d in docs).encode()).hexdigest(),
    }
    tmp = out_dir.with_name(out_dir.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    np.save(tmp / "vectors.npy", vecs)
    (tmp / "doc_ids.json").write_text(json.dumps([d.id for d in docs]), encoding="utf-8")
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if out_dir.exists():
        old = out_dir.with_name(out_dir.name + ".old")
        shutil.rmtree(old, ignore_errors=True)
        os.replace(out_dir, old)
        os.replace(tmp, out_dir)
        shutil.rmtree(old, ignore_errors=True)
    else:
        os.replace(tmp, out_dir)
    return manifest


class DenseIndex:
    def __init__(self, vectors: np.ndarray, ids: list[str], manifest: dict):
        self.vectors, self.ids, self.manifest = vectors, ids, manifest

    @classmethod
    def load(cls, index_dir: Path, expected: IndexSpec) -> DenseIndex:
        mpath = index_dir / "manifest.json"
        if not mpath.exists():
            raise StaleIndexError(f"no index at {index_dir}")
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        have = manifest["spec"]
        norm = lambda k, v: posix(v) if k == "model" and isinstance(v, str) else v  # noqa: E731
        diff = {  # recorded model paths may use Windows separators; compare them platform-neutrally
            k: (have.get(k), v)
            for k, v in asdict(expected).items()
            if norm(k, have.get(k)) != norm(k, v)
        }
        if diff:
            raise StaleIndexError(f"index does not match requested spec (index, wanted): {diff}")
        vecs = np.load(index_dir / "vectors.npy")
        ids = json.loads((index_dir / "doc_ids.json").read_text(encoding="utf-8"))
        if vecs.dtype != np.float32 or vecs.shape != (len(ids), manifest["dim"]):
            raise StaleIndexError("vectors.npy does not match its manifest")
        return cls(np.ascontiguousarray(vecs), ids, manifest)

    def search_vec(self, q: np.ndarray, k: int) -> list[tuple[str, float]]:
        """Exact search. Full lexsort so ties (after rounding to 7 decimals, float32 noise)
        break by ascending document id deterministically."""
        scores = self.vectors @ q.astype(np.float32)
        if not hasattr(self, "_id_rank"):
            order = np.argsort(np.array(self.ids, dtype=object), kind="stable")
            self._id_rank = np.empty(len(self.ids), dtype=np.int64)
            self._id_rank[order] = np.arange(len(self.ids))
        top = np.lexsort((self._id_rank, -np.round(scores.astype(np.float64), 7)))[:k]
        return [(self.ids[i], float(scores[i])) for i in top]
