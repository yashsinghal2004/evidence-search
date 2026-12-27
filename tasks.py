"""Cross-platform task runner (Windows has no `make`). Same targets as the Makefile.

python tasks.py help
python tasks.py smoke
python tasks.py <task> [extra args]    # extra args go to the task's command(s), see `help`
python tasks.py <task> --dry-run       # print the resolved commands without running them
"""

from __future__ import annotations

import subprocess
import sys

PY = sys.executable
M = "evidence_search"


def mod(name: str, *args: str) -> list[str]:
    return [PY, "-m", f"{M}.{name}", *args]


# name -> (description, commands, where extra CLI args are forwarded: "all" | "last" | "none")
TASKS: dict[str, tuple[str, list[list[str]], str]] = {
    "install": (
        "install package + dev deps",
        [[PY, "-m", "pip", "install", "-e", ".[dev]"]],
        "none",
    ),
    "test": ("unit tests (offline)", [[PY, "-m", "pytest", "-q"]], "all"),
    "lint": (
        "ruff lint + format check",
        [[PY, "-m", "ruff", "check", "."], [PY, "-m", "ruff", "format", "--check", "."]],
        "none",
    ),
    "fmt": (
        "auto-format",
        [[PY, "-m", "ruff", "format", "."], [PY, "-m", "ruff", "check", "--fix", "."]],
        "none",
    ),
    "smoke": ("offline fixture -> API -> expected rankings", [mod("smoke")], "none"),
    "doctor": ("list which artifacts exist / are missing for each stage", [mod("doctor")], "all"),
    "fetch-models": (
        "download both base models at pinned revisions",
        [mod("models_cmd", "fetch")],
        "all",
    ),
    "verify-models": (
        "check local base models against the pinned lock",
        [mod("models_cmd", "verify")],
        "all",
    ),
    "data": ("download SciFact + write manifest", [mod("datacmd", "build")], "none"),
    "validate-data": (
        "verify data integrity, build + audit validation split",
        [mod("datacmd", "validate")],
        "none",
    ),
    "index": (
        "encode SciFact with MiniLM -> artifacts/index/minilm-base",
        [mod("pipeline", "index")],
        "all",
    ),
    "eval-dev": (
        "BM25 / dense / hybrid on VALIDATION -> runs/<id>",
        [mod("pipeline", "eval-dev")],
        "all",
    ),
    "mine": ("mine hard negatives from TRAIN queries", [mod("mine")], "all"),
    "train-smoke": ("tiny real-model training sanity check", [mod("train", "smoke")], "all"),
    "train": (
        "D0 then D1 fine-tuning (slow on CPU, ~1h); pass --tag NAME to avoid clashes",
        [mod("train", "D0"), mod("train", "D1")],
        "all",
    ),
    "first-stage": (
        "write validation first-stage candidates (hybrid E and BM25); --first-stage X for one",
        [mod("firststage", "--first-stage", "hybrid"), mod("firststage", "--first-stage", "bm25")],
        "all",
    ),
    "rerank-dev": (
        "pretrained cross-encoder on validation: hybrid-E and BM25 first stages (long)",
        [
            mod("rerank", "--retriever", "D1", "--first-stage", "hybrid"),
            mod("rerank", "--retriever", "D1", "--first-stage", "bm25"),
        ],
        "none",
    ),
    "train-reranker": (
        "G: bounded cross-encoder fine-tune; resolves candidates itself; --preflight checks only",
        [mod("train_reranker", "--batch-size", "8")],
        "all",
    ),
    "benchmark-inference": (
        "torch vs ONNX FP32 vs ONNX INT8 on identical pairs",
        [mod("optimize", "export"), mod("optimize", "bench")],
        "last",
    ),
    "load-test": (
        "HTTP load test: bm25 / hybrid / rerank (historical harness, long)",
        [mod("loadtest", "run")],
        "all",
    ),
    "drill": ("reranker failure + recovery drill", [mod("loadtest", "drill")], "all"),
    "serve-benchmark": (
        "validation serving benchmark A/E/F/G (separate server per variant)",
        [mod("servebench", "run")],
        "all",
    ),
    "demo": (
        "offline answer demo: supported answer, abstention, verifier outage (no model, no network)",
        [mod("demo")],
        "none",
    ),
    "answer-eval": (
        "answer evaluation on the development set -> new runs/ directory (extractive, offline)",
        [mod("rag.evalrun", "run")],
        "all",
    ),
    "llm-doctor": (
        "is the local generator ready? (needs EVIDENCE_GENERATOR_URL and _MODEL)",
        [mod("rag.evalrun", "doctor")],
        "none",
    ),
    "answer-compare": (
        "pass / fail / insufficient_evidence between two answer-eval runs (--baseline --candidate)",
        [mod("rag.compare")],
        "all",
    ),
    "cache-bench": (
        "cache experiment on the real models, validation queries (pass --variant E --n 200)",
        [mod("cachebench")],
        "all",
    ),
    "ingest-bench": (
        "ingestion experiment (pass --name --source [--limit] [--encoder])",
        [mod("ingestbench")],
        "all",
    ),
    "check-evidence": (
        "fail if the README results block drifts from the saved run files (model-free)",
        [mod("evidence", "--check")],
        "none",
    ),
    "decision-check": (
        "validation-only paired comparisons + regression audit -> docs/decision_check.md",
        [mod("decisions")],
        "all",
    ),
    "freeze": (
        "apply pre-registered selection rule -> read-only manifest",
        [mod("freeze")],
        "all",
    ),
    "eval-final": (
        "ONE-TIME official test evaluation (set EVIDENCE_ALLOW_TEST=1)",
        [mod("final_eval")],
        "all",
    ),
    "report": (
        "build docs/report.md + plots from explicit/pinned run dirs (--check to validate)",
        [mod("report")],
        "all",
    ),
    "scale-test": (
        "FAISS flat vs HNSW on 100k Quora docs (separate from relevance evaluation)",
        [mod("scale", "run")],
        "all",
    ),
    "search": (
        "demo CLI search: tasks.py search 'your query' [--variant E --config ...]",
        [mod("cli", "search")],
        "all",
    ),
    "serve": (
        "start API on 127.0.0.1:8000 (offline fixture demo, BM25)",
        [
            [
                PY,
                "-m",
                "uvicorn",
                "--factory",
                f"{M}.api:create_app",
                "--host",
                "127.0.0.1",
                "--port",
                "8000",
            ]
        ],
        "all",
    ),
    "serve-scifact": (
        "start API with real SciFact variants (needs local models/indexes; see `doctor`)",
        [
            [
                PY,
                "-m",
                "uvicorn",
                "--factory",
                f"{M}.api:create_app",
                "--host",
                "127.0.0.1",
                "--port",
                "8000",
            ]
        ],
        "all",
    ),
}

SERVE_SCIFACT_ENV = {
    "EVIDENCE_VARIANTS_CONFIG": "configs/variants.scifact.json",
    "HF_HUB_OFFLINE": "1",
    "TIMEOUT_S": "30",
}


def plan(name: str, extra: list[str]) -> list[list[str]]:
    """Commands to run for `name`, with the extra CLI args forwarded as the task specifies."""
    _, cmds, fwd = TASKS[name]
    cmds = [list(c) for c in cmds]
    if name == "first-stage" and "--first-stage" in extra:
        cmds = cmds[:1]
        cmds[0] = [c for c in cmds[0] if c not in ("--first-stage", "hybrid")]
    if fwd == "all":
        return [c + extra for c in cmds]
    if fwd == "last":
        return cmds[:-1] + [cmds[-1] + extra]
    if extra:
        raise SystemExit(f"task {name!r} takes no extra arguments (got {extra})")
    return cmds


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    name = argv[0] if argv else "help"
    extra = argv[1:]
    if name == "help" or name not in TASKS:
        print("targets (extra args after the target are forwarded to its command):")
        for k, (desc, _, _) in TASKS.items():
            print(f"  {k:<20} {desc}")
        print("  (long jobs need HF_HUB_OFFLINE=1 and the downloaded models/; see docs/setup.md)")
        return 0 if name == "help" else 1
    dry = "--dry-run" in extra and name not in ("train-reranker",)
    extra = [e for e in extra if not (dry and e == "--dry-run")]
    import os

    env = dict(os.environ)
    if name == "serve-scifact":
        env.update({k: v for k, v in SERVE_SCIFACT_ENV.items() if k not in env})
    for cmd in plan(name, extra):
        print("$", " ".join(cmd), flush=True)
        if dry:
            continue
        rc = subprocess.call(cmd, env=env)
        if rc:
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
