"""Blinded human review of two answer runs, in randomized order.

    python -m evidence_search.rag.blind_review make-packet --a A.answers.jsonl --b B.answers.jsonl \
        --passages evals/answer/corpus.jsonl --out private_review/pilot1 --seed 7
    python -m evidence_search.rag.blind_review aggregate --out-dir private_review/pilot1 \
        SHEET1.jsonl [SHEET2.jsonl ...] --save aggregate.json

`make-packet` writes `sheet.jsonl` (what a reviewer sees: question, source passages, answers X and Y
in a per-question random order, blank rubric fields) and `key.json` (which system is X or Y). Give
reviewers ONLY the sheet. `aggregate` unblinds completed sheets and writes counts only: no question
text, no answer text, no reviewer free text. Nothing here invents a reviewer: an incomplete sheet is
rejected, and sheets from reviewer ids starting with SYNTHETIC are labelled as wiring tests.

Private material lives under `private_review/` (git-ignored); only the aggregate is shareable."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

SUPPORT = ("supported", "partly_supported", "unsupported")
PREFER = ("X", "Y", "tie", "neither")
ABSTAIN = ("appropriate", "should_have_answered", "should_have_abstained", "not_applicable")
RUBRIC_FIELDS = (
    "claims_support_X",
    "claims_support_Y",
    "citations_relevant_X",
    "citations_relevant_Y",
    "omissions",
    "abstention",
    "preferred",
    "reviewer_id",
)


def _read(path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def make_packet(a_file, b_file, passages_file, out_dir, seed: int) -> Path:
    out = Path(out_dir)
    if "runs" in out.resolve().parts or "private_review" not in out.resolve().parts:
        raise SystemExit("packets must live under a private_review/ directory (git-ignored)")
    A = {r["id"]: r for r in _read(a_file)}
    B = {r["id"]: r for r in _read(b_file)}
    ids = sorted(set(A) & set(B))
    if not ids:
        raise SystemExit("the two answer files share no question ids")
    corpus = {}
    for d in _read(passages_file):
        corpus[d["id"]] = d
    rng = random.Random(seed)
    sheet, key = (
        [],
        {"seed": seed, "a_file": Path(a_file).name, "b_file": Path(b_file).name, "map": {}},
    )
    for qid in ids:
        flip = rng.random() < 0.5
        x, y = (B[qid], A[qid]) if flip else (A[qid], B[qid])
        key["map"][qid] = {"X": "b" if flip else "a", "Y": "a" if flip else "b"}
        cited = {
            c["passage_id"] for r in (A[qid], B[qid]) for cl in r["claims"] for c in cl["citations"]
        }
        docs = sorted({p.split("#")[0] for p in cited})
        sheet.append(
            {
                "id": qid,
                "question": A[qid]["question"],
                "source_documents": {d: corpus.get(d, {}).get("text", "") for d in docs},
                "answer_X": {"status": x["status"], "claims": x["claims"]},
                "answer_Y": {"status": y["status"], "claims": y["claims"]},
                **dict.fromkeys(RUBRIC_FIELDS),
            }
        )
    out.mkdir(parents=True, exist_ok=True)
    (out / "sheet.jsonl").write_text(
        "\n".join(json.dumps(r) for r in sheet) + "\n", encoding="utf-8"
    )
    (out / "key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    return out


def _check(row: dict) -> list[str]:
    errs = []
    for f in ("claims_support_X", "claims_support_Y"):
        v = row.get(f)
        if not isinstance(v, list) or any(x not in SUPPORT for x in v):
            errs.append(f"{f} must be a list of {SUPPORT}")
    for f in ("citations_relevant_X", "citations_relevant_Y"):
        if not isinstance(row.get(f), bool):
            errs.append(f"{f} must be true/false")
    if row.get("preferred") not in PREFER:
        errs.append(f"preferred must be one of {PREFER}")
    if row.get("abstention") not in ABSTAIN:
        errs.append(f"abstention must be one of {ABSTAIN}")
    if not row.get("reviewer_id"):
        errs.append("reviewer_id missing")
    return errs


def aggregate(out_dir, sheet_files: list[str]) -> dict:
    key = json.loads((Path(out_dir) / "key.json").read_text(encoding="utf-8"))
    errs, rows = [], []
    for f in sheet_files:
        for r in _read(f):
            e = _check(r)
            if r["id"] not in key["map"]:
                e.append("unknown question id")
            if e:
                errs.append(f"{Path(f).name}:{r.get('id')}: " + "; ".join(e))
            rows.append(r)
    if errs:
        raise SystemExit("INCOMPLETE OR INVALID SHEETS:\n  " + "\n  ".join(errs[:12]))
    reviewers = sorted({r["reviewer_id"] for r in rows})
    synthetic = all(str(x).upper().startswith("SYNTHETIC") for x in reviewers)
    sysof = {"a": "system_a", "b": "system_b"}
    agg = {"system_a": _zero(), "system_b": _zero()}
    wins = {"system_a": 0, "system_b": 0, "tie": 0, "neither": 0}
    for r in rows:
        m = key["map"][r["id"]]
        for side in ("X", "Y"):
            s = agg[sysof[m[side]]]
            s["answers_reviewed"] += 1
            for v in r[f"claims_support_{side}"]:
                s["claims"] += 1
                s[v] += 1
            s["citation_sets_relevant"] += bool(r[f"citations_relevant_{side}"])
        p = r["preferred"]
        wins[sysof[m[p]] if p in ("X", "Y") else p] += 1
    return {
        "label": "SYNTHETIC wiring test: not human evidence" if synthetic else "human review",
        "reviewers": len(reviewers),
        "questions": len({r["id"] for r in rows}),
        "sheets": len(sheet_files),
        "systems": agg,
        "preferred": wins,
        "abstention_judgements": {k: sum(r["abstention"] == k for r in rows) for k in ABSTAIN},
        "note": "counts only; no question, answer or free-text content",
    }


def _zero():
    return {
        "answers_reviewed": 0,
        "claims": 0,
        "supported": 0,
        "partly_supported": 0,
        "unsupported": 0,
        "citation_sets_relevant": 0,
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="evidence_search.rag.blind_review")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make-packet")
    m.add_argument("--a", required=True)
    m.add_argument("--b", required=True)
    m.add_argument("--passages", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--seed", type=int, default=0)
    g = sub.add_parser("aggregate")
    g.add_argument("--out-dir", required=True)
    g.add_argument("--save")
    g.add_argument("sheets", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "make-packet":
        print(make_packet(a.a, a.b, a.passages, a.out, a.seed))
    else:
        res = aggregate(a.out_dir, a.sheets)
        text = json.dumps(res, indent=1)
        if a.save:
            Path(a.save).write_text(text, encoding="utf-8")
        print(text)


if __name__ == "__main__":
    main()
