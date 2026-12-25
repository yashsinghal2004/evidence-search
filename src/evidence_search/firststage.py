"""First-stage candidate files for reranking: create them, and refuse unsuitable ones early.

`first_stage.json` maps query id -> ranked document ids. A reranker run is only meaningful if the
file comes from the right split, the right retriever, full depth, and real corpus documents, so
every consumer validates it BEFORE any expensive work starts."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from . import data, resolve, runs
from .corpus import load_corpus

DEPTH = 100


class CandidateError(ValueError):
    """A first-stage candidate file is missing, incomplete, from another split or retriever."""


def file_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validation_ids() -> list[str]:
    from .split import load_split

    return sorted(load_split(data.DATA_DIR)["val_ids"])


def validate_first_stage(
    path: str | Path,
    *,
    retriever: str,
    expect_index: str | None = None,
    expect_query_ids: list[str] | None = None,
    corpus_ids: set[str] | None = None,
    min_depth: int = DEPTH,
    allow_missing_config: bool = False,
) -> dict:
    """Return the sibling run config; raise CandidateError on any incompatibility."""
    path = resolve.portable(path)
    if not path.is_file():
        raise CandidateError(f"first-stage file not found: {path}")
    cfg_path = path.parent / "config.json"
    cfg: dict = {}
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    elif not allow_missing_config:
        raise CandidateError(f"{path.parent} has no config.json, cannot verify its split/retriever")
    problems = []
    if cfg.get("split") != "validation":
        problems.append(f"split is {cfg.get('split')!r}, need 'validation'")
    kind = cfg.get("first_stage")
    if kind != retriever:
        problems.append(f"first stage is {kind!r}, need {retriever!r}")
    if expect_index and retriever != "bm25":
        have = resolve.posix(cfg.get("index", ""))
        if have != resolve.posix(expect_index):
            problems.append(f"built on index {have!r}, need {resolve.posix(expect_index)!r}")
    ranks = json.loads(path.read_text(encoding="utf-8"))
    want = expect_query_ids if expect_query_ids is not None else validation_ids()
    if set(ranks) != set(want):
        problems.append(
            f"query ids differ from the validation split: {len(set(ranks) ^ set(want))} not shared"
        )
    short = [q for q, ids in ranks.items() if len(ids) < min_depth or len(set(ids)) != len(ids)]
    if short:
        problems.append(f"{len(short)} queries have <{min_depth} or duplicate candidates")
    if corpus_ids is None:
        corpus_ids = {d.id for d in load_corpus(data.DATA_DIR / "corpus.jsonl")}
    unknown = {d for ids in ranks.values() for d in ids} - corpus_ids
    if unknown:
        problems.append(f"{len(unknown)} candidate ids are not in the corpus")
    if problems:
        raise CandidateError(f"{path}: " + "; ".join(problems))
    return cfg


def resolve_first_stage(arg: str | None, retriever: str = "hybrid", root: Path = Path("runs")):
    """Explicit path or run dir, else the run pinned in the selection manifest, else the newest
    first-stage / rerank-dev run of that retriever. Raises with the command that creates one."""
    if arg:
        p = resolve.portable(arg)
        return p / "first_stage.json" if p.is_dir() else p
    man = resolve.MANIFEST
    if man.exists():
        pinned = json.loads(man.read_text(encoding="utf-8")).get("sources", {})
        key = "rerank_E" if retriever == "hybrid" else "rerank_bm25"
        if key in pinned and (resolve.portable(pinned[key]) / "first_stage.json").exists():
            return resolve.portable(pinned[key]) / "first_stage.json"
    for kind in ("first-stage", "rerank-dev"):
        try:
            return runs.find_run(kind, lambda c: c.get("first_stage") == retriever, root) / (
                "first_stage.json"
            )
        except FileNotFoundError:
            continue
    raise CandidateError(
        f"no {retriever} first-stage candidates found; create them with: "
        f"python tasks.py first-stage --first-stage {retriever}"
    )


def main(argv: list[str] | None = None) -> int:
    """Create a validation first-stage run (no cross-encoder scoring; takes seconds)."""
    p = argparse.ArgumentParser(description=main.__doc__)
    p.add_argument("--first-stage", default="hybrid", choices=["hybrid", "bm25"])
    p.add_argument("--retriever", default="D1", help="trained retriever used for hybrid (manifest)")
    p.add_argument("--run-id", default=None)
    a = p.parse_args(argv)
    from .pipeline import dev_data, load_searcher

    queries, _ = dev_data()
    model_dir, index_dir = resolve.retriever_paths(a.retriever, resolve.load_manifest())
    s = load_searcher(str(model_dir), index_dir)
    cfg = {
        "split": "validation",
        "first_stage": a.first_stage,
        "index": str(index_dir),
        "encoder": str(model_dir),
        "depth": DEPTH,
        "n_queries": len(queries),
    }
    rd = runs.new_run_dir("first-stage", cfg, run_id=a.run_id)
    out = {q["id"]: [r["id"] for r in s.rank(q["text"], a.first_stage, DEPTH)[0]] for q in queries}
    runs.write_json(rd / "first_stage.json", out)
    validate_first_stage(
        rd / "first_stage.json", retriever=a.first_stage, expect_index=str(index_dir)
    )
    print("first-stage run:", rd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
