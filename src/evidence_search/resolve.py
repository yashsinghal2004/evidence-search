"""Locate trained artifacts from manifests and run records, never from hardcoded epochs or
Windows-style strings. Historical manifests hold backslash paths; `portable` reads them anywhere."""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath, PureWindowsPath

MANIFEST = Path("artifacts/serving/selection_manifest.json")
MODELS_ROOT = Path("artifacts/models")
INDEX_ROOT = Path("artifacts/index")


def portable(p: str | Path) -> Path:
    """`runs\\x\\y.json` (recorded on Windows) -> a path that works on this platform."""
    return Path(*PureWindowsPath(str(p)).parts) if "\\" in str(p) else Path(str(p))


def posix(p: str | Path) -> str:
    """Stable string form used when comparing recorded model paths across platforms."""
    return PurePosixPath(*PureWindowsPath(str(p)).parts).as_posix()


def best_epoch(epoch_metrics: list[dict]) -> int:
    """Epoch with the highest validation dense nDCG@10 (the rule train.py and freeze.py use)."""
    if not epoch_metrics:
        raise ValueError("no epoch metrics recorded")
    return int(max(epoch_metrics, key=lambda m: m["dense"]["nDCG@10"])["epoch"])


def best_epoch_from_run(run_dir: str | Path) -> int:
    f = portable(run_dir) / "epoch_metrics.json"
    return best_epoch(json.loads(f.read_text(encoding="utf-8")))


def load_manifest(path: str | Path = MANIFEST) -> dict:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"no selection manifest at {p}; run `tasks.py freeze`")
    return json.loads(p.read_text(encoding="utf-8"))


def selected_epoch(name: str, manifest: dict) -> int:
    try:
        return int(manifest["retriever_selected"][name])
    except KeyError as exc:
        raise KeyError(f"manifest has no selected epoch for retriever {name!r}") from exc


def retriever_paths(
    name: str,
    manifest: dict,
    seed: int = 42,
    models_root: Path = MODELS_ROOT,
    index_root: Path = INDEX_ROOT,
) -> tuple[Path, Path]:
    """(checkpoint dir, index dir) of the manifest-selected epoch: D1 -> epoch1, D1-seed42-e1."""
    e = selected_epoch(name, manifest)
    return models_root / f"{name}-seed{seed}" / f"epoch{e}", index_root / f"{name}-seed{seed}-e{e}"


BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
BASE_INDEX = INDEX_ROOT / "minilm-base"
G_CHECKPOINT = MODELS_ROOT / "reranker-G"


def variant_plan(manifest: dict, seed: int = 42, g_checkpoint: Path = G_CHECKPOINT) -> dict:
    """How to rebuild every final variant: names carry the manifest-selected epochs, so a winner
    at epoch 2 or 3 is honoured. Pure function of the manifest (reads no labels, loads no model)."""
    d0m, d0i = retriever_paths("D0", manifest, seed)
    d1m, d1i = retriever_paths("D1", manifest, seed)
    e0, e1 = selected_epoch("D0", manifest), selected_epoch("D1", manifest)
    return {
        "A_bm25": {"mode": "bm25", "encoder": None},
        "B_dense_base": {"mode": "dense", "encoder": (BASE_MODEL, BASE_INDEX)},
        "C_hybrid_base": {"mode": "hybrid", "encoder": (BASE_MODEL, BASE_INDEX)},
        f"D0_dense_e{e0}": {"mode": "dense", "encoder": (str(d0m), d0i)},
        f"D1_dense_e{e1}": {"mode": "dense", "encoder": (str(d1m), d1i)},
        f"E_hybrid_D1e{e1}": {"mode": "hybrid", "encoder": (str(d1m), d1i)},
        "F_rerank20_on_E": {"mode": "rerank", "first": f"E_hybrid_D1e{e1}", "reranker": None},
        "F_rerank20_on_bm25": {"mode": "rerank", "first": "A_bm25", "reranker": None},
        "G_reranker_ft": {
            "mode": "rerank",
            "first": f"E_hybrid_D1e{e1}",
            "reranker": str(g_checkpoint),
        },
    }
