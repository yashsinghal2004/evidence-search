"""Generate the README's headline tables from saved run files and flag drift.

The numbers in the README block between the evidence markers are rendered from four saved results
(historical test aggregate, validation decision check, serving benchmark, FAISS study). Nothing here
loads a model or reads a label file.

    python -m evidence_search.evidence --check     # exit 1 when the README block differs from the data
    python -m evidence_search.evidence --write     # rewrite the block from the data
"""

from __future__ import annotations

import argparse
import difflib
import json
import statistics
import sys
from pathlib import Path

START, END = "<!-- evidence:start -->", "<!-- evidence:end -->"
FINAL_EVAL = "20261223-141650-final-eval-89499e7eaef6"
DECISION = "20261224-160344-decision-check-4e44b146f98a"
SERVING = "20261224-124343-serving-benchmark-219a80c173bc"
SCALE = "20261224-scale-test-100k"
EF_SHOWN = "64"
ROWS = [
    ("A", "BM25", "A_bm25"),
    ("E", "BM25 + fine-tuned dense (RRF)", "E_hybrid_D1e1"),
    ("F", "E + pretrained cross-encoder (top 20)", "F_rerank20_on_E"),
    ("G", "E + fine-tuned cross-encoder (top 20)", "G_reranker_ft"),
]


def _load(root: Path, run: str, name: str) -> dict:
    path = root / "runs" / run / name
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise SystemExit(f"missing saved result: {path}") from None


def render(root: Path = Path(".")) -> str:
    test = _load(root, FINAL_EVAL, "metrics.json")
    dec = _load(root, DECISION, "result.json")
    sb = _load(root, SERVING, "summary.json")
    sc = _load(root, SCALE, "results.json")
    L = [
        START,
        "| variant | historical **test** nDCG@10 (300 queries) | **validation** nDCG@10 (121 queries) "
        "| HTTP P95, concurrency 1 (ms) | successful requests behind that P95 |",
        "|---|---|---|---|---|",
    ]
    for key, label, test_key in ROWS:
        runs = [r for k, r in sb[key]["runs"].items() if k.startswith("c1_")]
        p95 = statistics.median(r["p95_ms"] for r in runs)
        n_ok = sum(r["n_ok"] for r in runs)
        L.append(
            f"| **{key}** {label} | {test[test_key]['nDCG@10']:.4f} | {dec['means'][key]:.4f} "
            f"| {p95:,.0f} | {n_ok:,} over {len(runs)} runs |"
        )
    L += [
        "",
        f"Sources: test = `runs/{FINAL_EVAL}` (historical aggregate, scored once, unchanged); validation = "
        f"`runs/{DECISION}`; latency = `runs/{SERVING}` (median of the per-run P95 over 3 x 60 s runs, one server "
        "process per variant, load generator on the same laptop).",
        "",
        f"**Index-only scale study** (not SciFact, not an API latency): `runs/{SCALE}`.",
        "",
        "| 100,000 Quora questions, 1,000 separate query texts | batch-one P50 (ms) | mean top-10 overlap with exact "
        "| build (s) | serialized (MiB) |",
        "|---|---|---|---|---|",
    ]
    fl, hn = sc["flat"], sc["hnsw"]
    h = hn["by_ef_search"][EF_SHOWN]
    L.append(
        f"| FAISS IndexFlatIP (exact) | {fl['p50_ms']:.2f} | 1.000 | {fl['build_s']:.1f} "
        f"| {fl['serialized_bytes'] / 2**20:.0f} |"
    )
    L.append(
        f"| FAISS HNSW, M=32, efConstruction=200, efSearch={EF_SHOWN} | {h['p50_ms']:.2f} "
        f"| {h['mean_overlap_at_10_vs_exact']:.3f} | {hn['build_s']:.1f} | {hn['serialized_bytes'] / 2**20:.0f} |"
    )
    L += [
        "",
        f"Query encoding (MiniLM, batch of one) is paid separately: P50 {sc['query_encode_ms']['p50']:.1f} ms. "
        "MiB = 2^20 bytes. Overlap measures agreement with exact search, not relevance.",
        END,
    ]
    return "\n".join(L)


def current_block(readme: str) -> str:
    if START not in readme or END not in readme:
        raise SystemExit(f"README has no {START} ... {END} block")
    return readme[readme.index(START) : readme.index(END) + len(END)]


def check(readme_path: Path, root: Path) -> int:
    want = render(root)
    have = current_block(readme_path.read_text(encoding="utf-8"))
    if have.strip() == want.strip():
        print(f"evidence block matches saved results ({readme_path})")
        return 0
    diff = difflib.unified_diff(
        have.splitlines(), want.splitlines(), "README (current)", "saved results", lineterm=""
    )
    print("\n".join(diff))
    print("DRIFT: README evidence block differs from the saved results", file=sys.stderr)
    return 1


def write(readme_path: Path, root: Path) -> int:
    text = readme_path.read_text(encoding="utf-8")
    new = text.replace(current_block(text), render(root))
    readme_path.write_text(new, encoding="utf-8")
    print(f"updated {readme_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--write", action="store_true")
    ap.add_argument("--readme", default="README.md")
    ap.add_argument(
        "--root", default=".", help="directory holding runs/ (default: repository root)"
    )
    a = ap.parse_args(argv)
    fn = check if a.check else write
    return fn(Path(a.readme), Path(a.root))


if __name__ == "__main__":
    raise SystemExit(main())
