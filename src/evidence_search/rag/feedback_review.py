"""Turn de-identified feedback into reviewed regression cases (never straight into labels).

    python -m evidence_search.rag.feedback_review queue  FEEDBACK.jsonl --out QUEUE.jsonl
    python -m evidence_search.rag.feedback_review promote QUEUE.jsonl  --out CASES.json

Feedback records hold request id, doc id, rank and a relevant / not_relevant click (no query
text), written only with consent by POST /v1/feedback. `queue` groups recurring observations and
marks every item `pending`. `promote` accepts ONLY items a named reviewer set to `confirmed`
and writes minimal regression-case stubs; nothing is auto-labelled."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

MIN_RECURRENCE = 3


def build_queue(feedback_lines: list[str], min_recurrence: int = MIN_RECURRENCE) -> list[dict]:
    recs = []
    for line in feedback_lines:
        if not line.strip():
            continue
        r = json.loads(line)
        if {"request_id", "doc_id", "label"} <= set(r):
            recs.append(r)
    c = Counter((r["doc_id"], r["label"]) for r in recs)
    out = []
    for (doc_id, label), n in sorted(c.items(), key=lambda t: (-t[1], t[0])):
        if n < min_recurrence:
            continue
        out.append(
            {
                "doc_id": doc_id,
                "label": label,
                "count": n,
                "distinct_requests": len(
                    {r["request_id"] for r in recs if r["doc_id"] == doc_id and r["label"] == label}
                ),
                "review_status": "pending",
                "reviewer_id": "",
                "hypothesis": "",
            }
        )
    return out


def promote(queue: list[dict]) -> list[dict]:
    cases = []
    for item in queue:
        if item.get("review_status") != "confirmed" or not item.get("reviewer_id"):
            continue
        cases.append(
            {
                "id": f"fb-{item['doc_id']}-{item['label']}",
                "source": "reviewed_feedback",
                "doc_id": item["doc_id"],
                "observed_label": item["label"],
                "recurrence": item["count"],
                "hypothesis": item.get("hypothesis", ""),
                "needs": "write the minimal reproducing question or proposal, then add it to the regression file",
            }
        )
    return cases


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("queue")
    q.add_argument("feedback")
    q.add_argument("--out", required=True)
    q.add_argument("--min-recurrence", type=int, default=MIN_RECURRENCE)
    p = sub.add_parser("promote")
    p.add_argument("queue")
    p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "queue":
        lines = Path(a.feedback).read_text(encoding="utf-8").splitlines()
        items = build_queue(lines, a.min_recurrence)
        Path(a.out).write_text(
            "\n".join(json.dumps(i) for i in items) + ("\n" if items else ""), encoding="utf-8"
        )
        print(f"{len(items)} recurring observation(s) queued for human review")
    else:
        items = [
            json.loads(x)
            for x in Path(a.queue).read_text(encoding="utf-8").splitlines()
            if x.strip()
        ]
        cases = promote(items)
        Path(a.out).write_text(json.dumps(cases, indent=2), encoding="utf-8")
        print(f"{len(cases)} reviewed case(s) promoted")


if __name__ == "__main__":
    main()
