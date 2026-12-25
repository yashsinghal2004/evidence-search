"""Offline preflight: which prerequisites of each stage exist, and the command that makes the rest.
Reads only file names and small manifests; loads no model, touches no network, runs nothing."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import resolve

STAGES = [
    (
        "data",
        ["artifacts/data/scifact/corpus.jsonl", "artifacts/data/scifact/split.json"],
        "python tasks.py data && python tasks.py validate-data",
    ),
    (
        "base models",
        ["models/all-MiniLM-L6-v2/REVISION", "models/ms-marco-MiniLM-L6-v2/REVISION"],
        "python tasks.py fetch-models",
    ),
    ("base index", ["artifacts/index/minilm-base/manifest.json"], "python tasks.py index"),
    ("training pairs", ["artifacts/train/pairs.jsonl"], "python tasks.py mine"),
    (
        "retrievers D0/D1",
        ["artifacts/models/D1-seed42", "artifacts/models/D0-seed42"],
        "python tasks.py train",
    ),
    (
        "selection manifest",
        ["artifacts/serving/selection_manifest.json"],
        "python tasks.py freeze --out <new path>",
    ),
    ("variants config", ["configs/variants.scifact.json"], "(tracked in git)"),
]


def check() -> list[dict]:
    rows = []
    for name, paths, fix in STAGES:
        missing = [p for p in paths if not Path(p).exists()]
        rows.append({"stage": name, "ok": not missing, "missing": missing, "fix": fix})
    # artifacts that depend on the manifest-selected epoch
    try:
        man = resolve.load_manifest()
        model_dir, index_dir = resolve.retriever_paths("D1", man)
        extra = [str(model_dir / "model.safetensors"), str(index_dir / "manifest.json")]
        miss = [p for p in extra if not Path(p).exists()]
        rows.append(
            {
                "stage": f"selected retriever D1 epoch {resolve.selected_epoch('D1', man)}",
                "ok": not miss,
                "missing": miss,
                "fix": "python tasks.py train",
            }
        )
    except (FileNotFoundError, KeyError):
        pass
    found = sorted(Path("runs").glob("*-first-stage-*/first_stage.json")) + sorted(
        Path("runs").glob("*-rerank-dev-*/first_stage.json")
    )
    rows.append(
        {
            "stage": "first-stage candidates (first-stage or rerank-dev run)",
            "ok": bool(found),
            "missing": [] if found else ["runs/*-first-stage-*/first_stage.json"],
            "fix": "python tasks.py first-stage",
        }
    )
    g = sorted(Path("artifacts/models").glob("reranker-*/model.safetensors"))
    rows.append(
        {
            "stage": "fine-tuned reranker (G)",
            "ok": bool(g),
            "missing": [] if g else ["artifacts/models/reranker-*/model.safetensors"],
            "fix": "python tasks.py train-reranker --preflight && python tasks.py train-reranker",
        }
    )
    return rows


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--json", action="store_true")
    p.add_argument("--strict", action="store_true", help="exit 2 when anything is missing")
    a = p.parse_args(argv)
    rows = check()
    if a.json:
        print(json.dumps(rows, indent=2))
    else:
        for r in rows:
            print(f"{'ok     ' if r['ok'] else 'MISSING'} {r['stage']}")
            for m in r["missing"]:
                print(f"          - {m}")
            if not r["ok"]:
                print(f"          next: {r['fix']}")
    return 2 if a.strict and not all(r["ok"] for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
