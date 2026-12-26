"""The one place that turns configuration into a `VariantRegistry`.

API, CLI, offline validation and benchmarks all call `load_registry`, so they run identical code
and weights. Two profiles:
  * fixture : the 14 invented documents shipped inside the package, BM25 only.
  * real    : a JSON config naming variants over local models and indexes
              (configs/variants.scifact.json).
Legacy env vars (EVIDENCE_INDEX / EVIDENCE_MODEL / EVIDENCE_RERANKER) still work and expose the
legacy mode names as variants. Nothing is downloaded here; missing artifacts raise an error."""

from __future__ import annotations

import hashlib
import json
import os
from importlib import resources
from pathlib import Path

from . import resolve
from .bm25 import BM25Index
from .corpus import load_corpus
from .service import Searcher
from .variants import StaleArtifactError, Variant, VariantRegistry

DEFAULT_CONFIG = Path("configs/variants.scifact.json")
FIXTURE_PACKAGE_DIR = Path(str(resources.files("evidence_search"))) / "fixtures" / "tiny"


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_fixture_corpus(corpus_path: str | Path) -> bool:
    """A corpus is the demo fixture iff its directory carries the fixture PROFILE.json marker
    (works for the source tree, an installed wheel and a copied container directory)."""
    marker = Path(corpus_path).resolve().parent / "PROFILE.json"
    try:
        return json.loads(marker.read_text(encoding="utf-8")).get("profile") == "fixture"
    except (OSError, ValueError):
        return False


def _check_expected(label: str, directory: Path, expect: dict | None) -> dict:
    """Hash weight and tokenizer files; compare with pinned values from the config if present."""
    got = {
        "weights": file_sha256(directory / "model.safetensors"),
        "tokenizer": file_sha256(directory / "tokenizer.json"),
    }
    for key, want in (expect or {}).items():
        if got.get(key) != want:
            raise StaleArtifactError(
                f"{label}: {key} sha256 {got.get(key)} != pinned {want} ({directory})"
            )
    return got


def _require(path: Path, what: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{what} not found: {path}")
    return path


def _load_config_registry(
    corpus_path: Path, config_path: Path, only: list[str] | None, manifest_path: Path
) -> VariantRegistry:
    _require(Path(corpus_path), "corpus")  # fail on missing data before any heavy import
    try:
        from .dense import DenseIndex, Encoder, corpus_fingerprint, make_spec
        from .rerank import CrossEncoder
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise RuntimeError(
            f"a variants config needs the ML dependencies ({e}); "
            'install them with: pip install -c requirements/constraints-ml.txt -e ".[ml]"'
        ) from e

    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    wanted = only or list(cfg["variants"])
    unknown = [n for n in wanted if n not in cfg["variants"]]
    if unknown:
        raise KeyError(f"unknown variants {unknown}; configured: {list(cfg['variants'])}")
    docs = load_corpus(corpus_path)
    bm25 = BM25Index(docs)
    manifest = resolve.load_manifest(manifest_path) if cfg.get("needs_manifest", True) else {}

    encoders: dict[str, tuple] = {}  # key -> (Encoder, DenseIndex, fingerprint)
    rerankers: dict[str, tuple] = {}

    def encoder(key: str):
        if key in encoders:
            return encoders[key]
        spec = cfg["encoders"][key]
        if "retriever" in spec:
            model_dir, index_dir = resolve.retriever_paths(spec["retriever"], manifest)
            model = str(model_dir)
        else:
            model, index_dir = spec["model"], Path(spec["index"])
            # a local checkpoint dir is used as is; a hub id maps to models/<name>
            model_dir = (
                Path(model) if Path(model).is_dir() else Path("models") / model.split("/")[-1]
            )
        fp = _check_expected(
            f"encoder {key}", _require(Path(model_dir), "encoder"), spec.get("expect")
        )
        enc = Encoder(model)
        idx = DenseIndex.load(_require(Path(index_dir), "dense index"), make_spec(docs, enc))
        encoders[key] = (
            enc,
            idx,
            {"encoder": fp["weights"], "index": file_sha256(Path(index_dir) / "vectors.npy")},
        )
        return encoders[key]

    def reranker(key: str):
        if key not in rerankers:
            spec = cfg["rerankers"][key]
            path = _require(Path(spec["path"]), "reranker")
            fp = _check_expected(f"reranker {key}", path, spec.get("expect"))
            ce = CrossEncoder(path)
            ce.revision = fp["weights"][:16]  # identity of the loaded weights, not a hub label
            rerankers[key] = (
                ce,
                {"reranker": fp["weights"], "reranker_tokenizer": fp["tokenizer"]},
            )
        return rerankers[key]

    variants: dict[str, Variant] = {}
    corpus_fp = corpus_fingerprint(docs)
    for name in wanted:
        v = cfg["variants"][name]
        enc = idx = ce = None
        fp = {"corpus": corpus_fp}
        if "encoder" in v:
            enc, idx, efp = encoder(v["encoder"])
            fp.update(efp)
        if "reranker" in v:
            ce, cfp = reranker(v["reranker"])
            fp.update(cfp)
        searcher = Searcher(docs, idx, enc, ce, v.get("depth", 20), bm25=bm25)
        variants[name] = Variant(
            name=name,
            mode=v["mode"],
            searcher=searcher,
            label=v.get("label", name),
            description=v.get("description", ""),
            fallback=tuple(f for f in v.get("fallback", []) if f in wanted),
            fingerprint=fp,
        )
    aliases = {a: t for a, t in cfg.get("aliases", {}).items() if t in variants}
    return VariantRegistry(
        variants,
        aliases,
        profile="real",
        data_version=cfg.get("data_version", corpus_path.parent.name),
        model_version="variants:" + ",".join(variants),
    )


def _legacy_registry(corpus_path: Path, data_version: str | None, fixture: bool) -> VariantRegistry:
    docs = load_corpus(corpus_path)
    dense = encoder = reranker = None
    model_version = "bm25-only"
    index_dir = os.environ.get("EVIDENCE_INDEX")
    if index_dir:  # refuse stale/mismatched indexes at startup
        from .dense import DenseIndex, Encoder, make_spec

        encoder = Encoder(
            os.environ.get("EVIDENCE_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        )
        dense = DenseIndex.load(Path(index_dir), make_spec(docs, encoder))
        model_version = f"dense:{encoder.revision[:12]}"
    if os.environ.get("EVIDENCE_RERANKER") == "1":
        from .rerank import CrossEncoder

        reranker = CrossEncoder()
        model_version += f"+ce:{reranker.revision[:8]}"
    depth = int(os.environ.get("EVIDENCE_RERANK_DEPTH", 20))
    s = Searcher(docs, dense, encoder, reranker, depth)
    variants = {"A": Variant("A", "bm25", s, "A BM25", "keyword search (BM25)")}
    aliases = {"bm25": "A"}
    for mode, label in (("dense", "dense"), ("hybrid", "hybrid"), ("rerank", "rerank")):
        variants[mode] = Variant(mode, mode, s, label, "configured through legacy env vars")
        aliases[mode] = mode
    variants["A"].fallback = ()
    variants["rerank"].fallback = ("hybrid", "A")
    variants["hybrid"].fallback = ("A",)
    variants["dense"].fallback = ("A",)
    return VariantRegistry(
        variants,
        aliases,
        profile="fixture" if fixture else "real",
        data_version=data_version or corpus_path.parent.name,
        model_version=model_version,
    )


def load_registry(
    corpus_path: str | os.PathLike | None = None,
    data_version: str | None = None,
    config_path: str | os.PathLike | None = None,
    only: list[str] | None = None,
    manifest_path: str | os.PathLike = resolve.MANIFEST,
) -> VariantRegistry:
    """Build the registry from (in order) explicit arguments, then environment variables:
    EVIDENCE_CORPUS, EVIDENCE_DATA_VERSION, EVIDENCE_VARIANTS_CONFIG, EVIDENCE_VARIANTS."""
    config_path = config_path or os.environ.get("EVIDENCE_VARIANTS_CONFIG")
    corpus_path = corpus_path or os.environ.get("EVIDENCE_CORPUS")
    if not corpus_path and config_path:
        corpus_path = json.loads(Path(config_path).read_text(encoding="utf-8")).get("corpus")
    corpus_path = Path(corpus_path or FIXTURE_PACKAGE_DIR / "corpus.jsonl")
    fixture = is_fixture_corpus(corpus_path)
    if only is None and os.environ.get("EVIDENCE_VARIANTS"):
        only = [v.strip() for v in os.environ["EVIDENCE_VARIANTS"].split(",") if v.strip()]
    if config_path and not fixture:
        reg = _load_config_registry(corpus_path, Path(config_path), only, Path(manifest_path))
    else:
        reg = _legacy_registry(corpus_path, data_version, fixture)
    if fixture:
        reg.data_version = (
            data_version or os.environ.get("EVIDENCE_DATA_VERSION") or "offline-fixture-tiny"
        )
    elif data_version or os.environ.get("EVIDENCE_DATA_VERSION"):
        reg.data_version = data_version or os.environ["EVIDENCE_DATA_VERSION"]
    return reg
