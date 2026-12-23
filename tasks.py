"""Cross-platform task runner (Windows has no `make`). Same targets as the Makefile.

python tasks.py help
python tasks.py smoke
"""

from __future__ import annotations

import subprocess
import sys

PY = sys.executable

TASKS: dict[str, tuple[str, list[list[str]]]] = {
    "install": ("install package + dev deps", [[PY, "-m", "pip", "install", "-e", ".[dev]"]]),
    "test": ("unit tests (offline)", [[PY, "-m", "pytest", "-q"]]),
    "lint": (
        "ruff lint + format check",
        [[PY, "-m", "ruff", "check", "."], [PY, "-m", "ruff", "format", "--check", "."]],
    ),
    "fmt": (
        "auto-format",
        [[PY, "-m", "ruff", "format", "."], [PY, "-m", "ruff", "check", "--fix", "."]],
    ),
    "smoke": ("offline fixture -> API -> expected rankings", [[PY, "-m", "evidence_search.smoke"]]),
    "data": ("download SciFact + write manifest", [[PY, "-m", "evidence_search.datacmd", "build"]]),
    "validate-data": (
        "verify data integrity, build + audit validation split",
        [[PY, "-m", "evidence_search.datacmd", "validate"]],
    ),
    "index": (
        "encode SciFact with MiniLM -> artifacts/index/minilm-base",
        [[PY, "-m", "evidence_search.pipeline", "index"]],
    ),
    "eval-dev": (
        "BM25 / dense / hybrid on VALIDATION -> runs/<id>",
        [[PY, "-m", "evidence_search.pipeline", "eval-dev"]],
    ),
    "mine": ("mine hard negatives from TRAIN queries", [[PY, "-m", "evidence_search.mine"]]),
    "train-smoke": (
        "tiny real-model training sanity check",
        [[PY, "-m", "evidence_search.train", "smoke"]],
    ),
    "train": (
        "D0 then D1 fine-tuning (slow on CPU, ~1h)",
        [[PY, "-m", "evidence_search.train", "D0"], [PY, "-m", "evidence_search.train", "D1"]],
    ),
    "rerank-dev": (
        "cross-encoder rerank, depths 10/20/50 on validation (E first stage)",
        [
            [
                PY,
                "-m",
                "evidence_search.rerank",
                "--model",
                r"artifacts\models\D1-seed42\epoch1",
                "--index-dir",
                r"artifacts\index\D1-seed42-e1",
            ]
        ],
    ),
    "train-reranker": (
        "G: bounded cross-encoder fine-tune (needs `rerank-dev` first)",
        [[PY, "-m", "evidence_search.train_reranker", "--batch-size", "8"]],
    ),
    "benchmark-inference": (
        "torch vs ONNX FP32 vs ONNX INT8 on identical pairs",
        [
            [PY, "-m", "evidence_search.optimize", "export"],
            [PY, "-m", "evidence_search.optimize", "bench"],
        ],
    ),
    "load-test": (
        "HTTP load test: bm25 / hybrid / rerank (long: ~40 min)",
        [[PY, "-m", "evidence_search.loadtest", "run"]],
    ),
    "drill": (
        "reranker failure + recovery drill",
        [[PY, "-m", "evidence_search.loadtest", "drill"]],
    ),
    "freeze": (
        "apply pre-registered selection rule -> read-only manifest",
        [[PY, "-m", "evidence_search.freeze"]],
    ),
    "eval-final": (
        "ONE-TIME official test evaluation (set EVIDENCE_ALLOW_TEST=1)",
        [[PY, "-m", "evidence_search.final_eval"]],
    ),
    "report": (
        "build docs/report.md + plots from run artifacts",
        [[PY, "-m", "evidence_search.report"]],
    ),
    "search": (
        "demo CLI search (QUERY='...')",
        [[PY, "-m", "evidence_search.cli", "search", "dietary fiber intake"]],
    ),
    "serve": (
        "start API on 127.0.0.1:8000",
        [
            [
                PY,
                "-m",
                "uvicorn",
                "--factory",
                "evidence_search.api:create_app",
                "--host",
                "127.0.0.1",
                "--port",
                "8000",
            ]
        ],
    ),
}


def main() -> int:
    name = sys.argv[1] if len(sys.argv) > 1 else "help"
    if name == "help" or name not in TASKS:
        print("targets:")
        for k, (desc, _) in TASKS.items():
            print(f"  {k:<10} {desc}")
        print("  (long jobs need HF_HUB_OFFLINE=1 and the downloaded models/; see STATUS.md)")
        return 0 if name == "help" else 1
    for cmd in TASKS[name][1]:
        print("$", " ".join(cmd), flush=True)
        rc = subprocess.call(cmd)
        if rc:
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
