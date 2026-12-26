"""Feedback -> reviewed regression workflow. All inputs here are SYNTHETIC, not real usage."""

from __future__ import annotations

import json

from evidence_search.rag import feedback_review as fr


def synth(doc, label, n):
    return [
        json.dumps(
            {
                "ts": 0,
                "request_id": f"synthetic-{doc}-{i}",
                "doc_id": doc,
                "rank": 1,
                "label": label,
                "model_version": "x",
            }
        )
        for i in range(n)
    ]


def test_queue_keeps_only_recurring_items_and_marks_them_pending():
    lines = synth("d1", "not_relevant", 4) + synth("d2", "relevant", 1) + ["", "{}"]
    q = fr.build_queue(lines)
    assert [(i["doc_id"], i["count"], i["review_status"]) for i in q] == [("d1", 4, "pending")]


def test_nothing_is_promoted_without_a_named_reviewer_and_confirmation():
    q = fr.build_queue(synth("d1", "not_relevant", 3))
    assert fr.promote(q) == []
    q[0]["review_status"] = "confirmed"
    assert fr.promote(q) == []  # confirmed but no reviewer id
    q[0]["reviewer_id"] = "TEST-ONLY"
    cases = fr.promote(q)
    assert cases[0]["source"] == "reviewed_feedback" and cases[0]["recurrence"] == 3


def test_queue_never_contains_query_text():
    lines = synth("d1", "not_relevant", 3)
    assert "question" not in json.dumps(fr.build_queue(lines))
