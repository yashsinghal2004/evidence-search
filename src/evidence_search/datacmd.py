"""`python -m evidence_search.datacmd build|validate` (make data / make validate-data)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import data, split
from .corpus import load_qrels


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["build", "validate"])
    p.add_argument("--dir", default=str(data.DATA_DIR))
    a = p.parse_args(argv)
    d = Path(a.dir)
    if a.cmd == "build":
        m = data.build(d)
        print(json.dumps(m["counts"]), "->", d / "manifest.json")
        return 0

    problems = data.validate(d)
    if problems:
        print("DATA INVALID:\n  " + "\n  ".join(problems))
        return 1
    queries = data._read_jsonl(d / "train_queries.jsonl")
    qrels = load_qrels(d / "train_qrels.tsv")
    sp = split.make_split(queries, qrels)
    audit = split.audit_split(sp, queries, qrels)
    split.save_split(sp, audit, d)
    print(json.dumps(audit, indent=2))
    if audit["errors"]:
        print("SPLIT INVALID")
        return 1
    print("data valid; split saved to", d / "split.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
