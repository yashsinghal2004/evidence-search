"""Command line interface: `evidence-search search "query"`."""

from __future__ import annotations

import argparse
import json
import sys

from .api import FIXTURE_DIR
from .corpus import load_corpus
from .service import Searcher
from .types import InvalidRequest


def _fmt(scores: dict) -> str:
    return " ".join(f"{k}={v:.3f}" for k, v in scores.items())


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="evidence-search")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search", help="run one query")
    s.add_argument("query")
    s.add_argument("--corpus", default=str(FIXTURE_DIR / "corpus.jsonl"))
    s.add_argument("--top-k", type=int, default=5)
    s.add_argument("--mode", default="bm25", choices=["bm25", "dense", "hybrid"])
    s.add_argument("--index-dir", default=None, help="dense index (needed for dense/hybrid)")
    s.add_argument("--json", action="store_true", help="machine-readable output")
    args = p.parse_args(argv)

    docs = load_corpus(args.corpus)
    dense = encoder = None
    if args.index_dir:
        from pathlib import Path

        from .dense import DenseIndex, Encoder, make_spec

        encoder = Encoder()
        dense = DenseIndex.load(Path(args.index_dir), make_spec(docs, encoder))
    searcher = Searcher(docs, dense, encoder)
    try:
        out = searcher.search(args.query, args.top_k, mode=args.mode)
    except InvalidRequest as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(
            json.dumps(
                {
                    "pipeline": out.pipeline,
                    "timings_ms": out.timings_ms,
                    "results": [r.__dict__ for r in out.results],
                },
                indent=2,
            )
        )
        return 0
    print(f"pipeline={out.pipeline}  results={len(out.results)}")
    if not out.results:
        print("(no documents share a term with this query)")
    for r in out.results:
        print(f"{r.rank:>2}. [{r.doc_id}] {_fmt(r.scores)}  {r.title}")
        print(f"      {r.snippet}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
