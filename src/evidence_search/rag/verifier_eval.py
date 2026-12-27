"""Measure support verifiers on labelled (evidence, claim, supported?) pairs.

The safety-critical number is the FALSE-SUPPORT rate: unsupported claims a verifier lets through.
The cost of a strict verifier is the FALSE-REJECT rate: faithful paraphrases it withholds. Both are
reported per split so thresholds picked on the calibration half are judged on the check half.
Pairs are author-written and unreviewed (see the provenance field); this compares verifiers, it
does not certify any of them.

    python -m evidence_search.rag.verifier_eval [--pairs PAIRS.jsonl] [--json out.json] [--no-nli]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .nli import NliSupportVerifier, TransformersNliScorer
from .verify import HeuristicSupportVerifier

PAIRS = Path("evals/answer/verifier_pairs.jsonl")


def load_pairs(path: Path = PAIRS) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def evaluate(verifier, pairs: list[dict]) -> dict:
    rows = []
    for p in pairs:
        v = verifier.verify(p["claim"], [p["evidence"]])
        rows.append(
            {
                **{k: p[k] for k in ("id", "category", "supported", "split")},
                "predicted": v.supported,
                "reasons": v.reasons,
            }
        )
    return {"verifier": verifier.id, "summary": summarise(rows), "rows": rows}


def _rates(rows: list[dict]) -> dict:
    pos = [r for r in rows if r["supported"]]
    neg = [r for r in rows if not r["supported"]]
    fs = sum(r["predicted"] for r in neg)
    fr = sum(not r["predicted"] for r in pos)
    return {
        "n": len(rows),
        "accuracy": (len(rows) - fs - fr) / len(rows) if rows else None,
        "false_support": f"{fs}/{len(neg)}",
        "false_reject": f"{fr}/{len(pos)}",
        "false_support_rate": fs / len(neg) if neg else None,
        "false_reject_rate": fr / len(pos) if pos else None,
    }


def summarise(rows: list[dict]) -> dict:
    out = {"all": _rates(rows)}
    for split in sorted({r["split"] for r in rows}):
        out[split] = _rates([r for r in rows if r["split"] == split])
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pairs", default=str(PAIRS))
    ap.add_argument("--json", help="write full per-pair results here")
    ap.add_argument("--no-nli", action="store_true", help="heuristic only (no model needed)")
    a = ap.parse_args(argv)
    pairs = load_pairs(Path(a.pairs))
    verifiers = [HeuristicSupportVerifier()]
    if not a.no_nli:
        scorer = TransformersNliScorer()
        verifiers += [NliSupportVerifier(scorer), NliSupportVerifier(scorer, tolerant=True)]
    results = [evaluate(v, pairs) for v in verifiers]
    print(f"{'verifier':58}{'split':13}{'acc':>6}{'false-support':>15}{'false-reject':>14}")
    for r in results:
        for split, s in r["summary"].items():
            line = f"{r['verifier']:58}{split:13}{s['accuracy']:6.2f}"
            print(line + f"{s['false_support']:>15}{s['false_reject']:>14}")
    if a.json:
        Path(a.json).write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
