"""Run records: unique directories with config, environment and machine-readable outputs."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import time
from importlib import metadata
from pathlib import Path

PKGS = [
    "torch",
    "sentence-transformers",
    "transformers",
    "numpy",
    "bm25s",
    "ir_measures",
    "ir_datasets",
    "fastapi",
    "onnxruntime",
]


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, timeout=10, check=True
        ).stdout.strip()
    except Exception:
        return None


def environment() -> dict:
    versions = {}
    for p in PKGS:
        try:
            versions[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    try:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        threads = torch.get_num_threads()
    except ImportError:
        device, threads = "cpu", None
    power = {}
    try:
        import psutil

        b = psutil.sensors_battery()
        if b is not None:
            power = {"on_battery": not b.power_plugged, "battery_percent": b.percent}
    except Exception:
        pass
    status = _git("status", "--porcelain")
    return {
        "git_revision": _git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "power": power,
        "device": device,
        "torch_threads": threads,
        "packages": versions,
    }


def new_run_dir(name: str, cfg: dict, root: Path = Path("runs"), run_id: str | None = None) -> Path:
    """Fresh run directory (never reused). `run_id` replaces the generated name."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    if run_id and f"-{name}-" not in run_id:
        raise ValueError(f"run id {run_id!r} must contain '-{name}-' so tools can find it")
    d = root / (run_id or f"{stamp}-{name}-{config_hash(cfg)}")
    d.mkdir(parents=True, exist_ok=False)
    (d / "config.json").write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")
    (d / "environment.json").write_text(json.dumps(environment(), indent=2), encoding="utf-8")
    return d


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def find_run(name: str, where=lambda cfg: True, root: Path = Path("runs")) -> Path:
    """Newest run directory `<stamp>-<name>-<hash>` whose config.json satisfies `where`."""
    for d in sorted(root.glob(f"*-{name}-*"), reverse=True):
        cfg_path = d / "config.json"
        if cfg_path.exists() and where(json.loads(cfg_path.read_text(encoding="utf-8"))):
            return d
    raise FileNotFoundError(f"no run named {name!r} matching the filter under {root}")
