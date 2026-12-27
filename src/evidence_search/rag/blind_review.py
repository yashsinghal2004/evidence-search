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

SCHEMA = "blind-review-2"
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


def _by_id(rows: list[dict], label: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for r in rows:
        if r["id"] in out:
            raise SystemExit(f"{label}: question {r['id']} appears more than once")
        out[r["id"]] = r
    return out


def _evidence(qid: str, ra: dict, rb: dict, corpus: dict) -> list[dict]:
    """The frozen retrieved evidence for one question, identical for both systems."""
    ev = {}
    for tag, r in (("A", ra), ("B", rb)):
        if "evidence" in r:
            ev[tag] = [{"passage_id": e["passage_id"], "text": e["text"]} for e in r["evidence"]]
        elif "passage_ids_sent" in r:  # older answer files: fall back to the pinned corpus text
            ev[tag] = [
                {"passage_id": p, "text": corpus.get(p.split("#")[0], {}).get("text", "")}
                for p in r["passage_ids_sent"]
            ]
    if (
        "A" in ev
        and "B" in ev
        and [e["passage_id"] for e in ev["A"]] != [e["passage_id"] for e in ev["B"]]
    ):
        raise SystemExit(f"{qid}: the two runs were given different evidence; not comparable")
    if not ev:
        if ra["status"] == "declined_out_of_scope" and rb["status"] == "declined_out_of_scope":
            return []
        raise SystemExit(
            f"{qid}: no frozen evidence recorded; re-run evalrun with the current --private-answers"
        )
    return ev.get("A") or ev["B"]


def make_packet(a_file, b_file, passages_file, out_dir, seed: int) -> Path:
    out = Path(out_dir)
    if "runs" in out.resolve().parts or "private_review" not in out.resolve().parts:
        raise SystemExit("packets must live under a private_review/ directory (git-ignored)")
    A, B = _by_id(_read(a_file), "A"), _by_id(_read(b_file), "B")
    if set(A) != set(B):
        raise SystemExit(
            "the two answer files cover different questions: only in A "
            f"{sorted(set(A) - set(B))}, only in B {sorted(set(B) - set(A))}"
        )
    ids = sorted(A)
    if not ids:
        raise SystemExit("the answer files are empty")
    corpus = {d["id"]: d for d in _read(passages_file)}
    rng = random.Random(seed)
    sheet = []
    key = {
        "schema": SCHEMA,
        "seed": seed,
        "a_file": Path(a_file).name,
        "b_file": Path(b_file).name,
        "ids": ids,
        "map": {},
        "claims": {},
        "scope_cases": [],
    }
    for qid in ids:
        if A[qid].get("question") != B[qid].get("question"):
            raise SystemExit(f"{qid}: the two runs were asked different questions")
        flip = rng.random() < 0.5
        x, y = (B[qid], A[qid]) if flip else (A[qid], B[qid])
        key["map"][qid] = {"X": "b" if flip else "a", "Y": "a" if flip else "b"}
        key["claims"][qid] = {"X": len(x["claims"]), "Y": len(y["claims"])}
        evidence = _evidence(qid, A[qid], B[qid], corpus)
        scope = A[qid]["status"] == B[qid]["status"] == "declined_out_of_scope"
        if scope:
            key["scope_cases"].append(qid)
        sheet.append(
            {
                "id": qid,
                "question": A[qid]["question"],
                "scope_case": scope,
                "evidence": evidence,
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


def _check(row: dict, key: dict) -> list[str]:
    """Problems with one completed row, judged against the key (not against the sheet itself)."""
    errs = []
    n = key["claims"][row["id"]]
    for side in ("X", "Y"):
        v = row.get(f"claims_support_{side}")
        if not isinstance(v, list) or any(x not in SUPPORT for x in v):
            errs.append(f"claims_support_{side} must be a list of {SUPPORT}")
        elif len(v) != n[side]:
            errs.append(
                f"claims_support_{side} needs exactly one rating per displayed claim "
                f"({n[side]}), got {len(v)}"
            )
        shown = row.get(f"answer_{side}", {}).get("claims")
        if shown is not None and len(shown) != n[side]:
            errs.append(f"answer_{side} was altered after the packet was made")
        c = row.get(f"citations_relevant_{side}")
        if n[side] == 0:
            if c is not None:
                errs.append(f"citations_relevant_{side} must be null for an answer with no claims")
        elif not isinstance(c, bool):
            errs.append(f"citations_relevant_{side} must be true/false")
    if row.get("preferred") not in PREFER:
        errs.append(f"preferred must be one of {PREFER}")
    if row.get("abstention") not in ABSTAIN:
        errs.append(f"abstention must be one of {ABSTAIN}")
    if not row.get("reviewer_id"):
        errs.append("reviewer_id missing")
    return errs


def aggregate(out_dir, sheet_files: list[str], min_reviewers: int = 1) -> dict:
    key = json.loads((Path(out_dir) / "key.json").read_text(encoding="utf-8"))
    if key.get("schema") != SCHEMA:
        raise SystemExit(f"key.json is not {SCHEMA}; make a new packet with this version")
    required = set(key["ids"])
    errs, rows, seen = [], [], set()
    for f in sheet_files:
        name, ids, file_reviewers = Path(f).name, [], set()
        for r in _read(f):
            ids.append(r["id"])
            file_reviewers.add(r.get("reviewer_id"))
            if r["id"] not in required:
                errs.append(f"{name}:{r['id']}: unknown question id")
                continue
            e = _check(r, key)
            if (r.get("reviewer_id"), r["id"]) in seen:
                e.append("this reviewer already rated this question")
            seen.add((r.get("reviewer_id"), r["id"]))
            if e:
                errs.append(f"{name}:{r['id']}: " + "; ".join(e))
            rows.append(r)
        if len(ids) != len(set(ids)):
            errs.append(f"{name}: a question appears more than once")
        if missing := sorted(required - set(ids)):
            errs.append(f"{name}: missing required questions {missing[:6]}")
        if len(file_reviewers) > 1:
            errs.append(f"{name}: more than one reviewer_id in one sheet")
    if errs:
        raise SystemExit("INCOMPLETE OR INVALID SHEETS:\n  " + "\n  ".join(errs[:12]))
    reviewers = sorted({r["reviewer_id"] for r in rows})
    flags = {str(x).upper().startswith("SYNTHETIC") for x in reviewers}
    if len(flags) > 1:
        raise SystemExit("synthetic and human sheets must not be aggregated together")
    synthetic = flags == {True}
    if len(reviewers) < min_reviewers:
        raise SystemExit(f"{len(reviewers)} reviewer(s); at least {min_reviewers} required")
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
            s["citation_sets_relevant"] += r[f"citations_relevant_{side}"] is True
        p = r["preferred"]
        wins[sysof[m[p]] if p in ("X", "Y") else p] += 1
    return {
        "label": "SYNTHETIC wiring test: not human evidence" if synthetic else "human review",
        "schema": SCHEMA,
        "reviewers": len(reviewers),
        "questions": len(required),
        "scope_cases_included": len(key["scope_cases"]),
        "ratings": len(rows),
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
    g.add_argument("--min-reviewers", type=int, default=1)
    g.add_argument("sheets", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "make-packet":
        print(make_packet(a.a, a.b, a.passages, a.out, a.seed))
    else:
        res = aggregate(a.out_dir, a.sheets, a.min_reviewers)
        text = json.dumps(res, indent=1)
        if a.save:
            Path(a.save).write_text(text, encoding="utf-8")
        print(text)


if __name__ == "__main__":
    main()
