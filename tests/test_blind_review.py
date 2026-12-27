"""Blinded review workflow. Synthetic data only: no reviewer, label or judgement here is real."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evidence_search.rag import blind_review as br
from evidence_search.rag import evalrun


def _answers(path, tag):
    rows = [
        {
            "id": f"q{i}",
            "status": "answered",
            "question": f"question {i}",
            "evidence": [{"passage_id": "e01#p0", "text": "frozen passage text"}],
            "claims": [
                {"text": f"{tag} claim {i}", "citations": [{"passage_id": "e01#p0", "quote": "x"}]}
            ],
        }
        for i in range(12)
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return path


@pytest.fixture()
def packet(tmp_path):
    a, b = _answers(tmp_path / "a.jsonl", "A"), _answers(tmp_path / "b.jsonl", "B")
    out = tmp_path / "private_review" / "p1"
    br.make_packet(a, b, "evals/answer/corpus.jsonl", out, seed=3)
    return out


def test_order_is_randomized_and_the_sheet_does_not_reveal_the_system(packet):
    sheet = [json.loads(x) for x in (packet / "sheet.jsonl").read_text().splitlines()]
    key = json.loads((packet / "key.json").read_text())
    sides = {key["map"][r["id"]]["X"] for r in sheet}
    assert sides == {"a", "b"}  # both orders occur
    text = (packet / "sheet.jsonl").read_text()
    assert '"system' not in text and "a.jsonl" not in text and "b.jsonl" not in text
    assert all(r["claims_support_X"] is None for r in sheet)  # blank rubric


def test_same_seed_gives_the_same_order_and_a_different_seed_does_not(tmp_path):
    a, b = _answers(tmp_path / "a.jsonl", "A"), _answers(tmp_path / "b.jsonl", "B")
    k = {}
    for seed in (1, 1, 2):
        out = tmp_path / "private_review" / f"s{seed}_{len(k)}"
        br.make_packet(a, b, "evals/answer/corpus.jsonl", out, seed)
        k[len(k)] = json.loads((out / "key.json").read_text())["map"]
    assert k[0] == k[1] and k[0] != k[2]


def test_packets_outside_private_review_are_refused(tmp_path):
    a, b = _answers(tmp_path / "a.jsonl", "A"), _answers(tmp_path / "b.jsonl", "B")
    with pytest.raises(SystemExit, match="private_review"):
        br.make_packet(a, b, "evals/answer/corpus.jsonl", tmp_path / "shared", 1)


def _complete(packet, reviewer="SYNTHETIC-R1", prefer="X"):
    rows = [json.loads(x) for x in (packet / "sheet.jsonl").read_text().splitlines()]
    for r in rows:
        r.update(
            claims_support_X=["supported"],
            claims_support_Y=["unsupported"],
            citations_relevant_X=True,
            citations_relevant_Y=False,
            omissions="none",
            abstention="not_applicable",
            preferred=prefer,
            reviewer_id=reviewer,
        )
    f = packet / f"done_{reviewer}.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return f


def test_aggregate_unblinds_and_contains_counts_only(packet):
    f = _complete(packet)
    res = br.aggregate(packet, [str(f)])
    assert res["label"].startswith("SYNTHETIC") and res["questions"] == 12 and res["reviewers"] == 1
    s = res["systems"]
    assert s["system_a"]["claims"] + s["system_b"]["claims"] == 24
    assert s["system_a"]["supported"] + s["system_b"]["supported"] == 12
    assert sum(res["preferred"].values()) == 12
    blob = json.dumps(res)
    assert "question 1" not in blob and "claim" not in blob.replace("claims", "")


def test_incomplete_or_invalid_sheets_are_rejected_not_filled_in(packet):
    rows = [json.loads(x) for x in (packet / "sheet.jsonl").read_text().splitlines()]
    f = packet / "blank.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    with pytest.raises(SystemExit, match="INCOMPLETE"):
        br.aggregate(packet, [str(f)])
    bad = _complete(packet)
    rows = [json.loads(x) for x in bad.read_text().splitlines()]
    rows[0]["preferred"] = "maybe"
    bad.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    with pytest.raises(SystemExit, match="preferred"):
        br.aggregate(packet, [str(bad)])


def test_real_looking_reviewer_ids_are_labelled_human_review(packet):
    f = _complete(packet, reviewer="reviewer-01")
    assert br.aggregate(packet, [str(f)])["label"] == "human review"


def test_evalrun_writes_private_answer_text_outside_runs_and_not_into_records(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(evalrun, "RUNS_ROOT", tmp_path / "runs")
    priv = tmp_path / "private_review" / "answers"
    d = evalrun.cmd_run(
        type(
            "A",
            (),
            dict(
                generator="extractive",
                tag="p",
                cache="off",
                repeat=2,
                warmup=0,
                private_answers=str(priv),
            ),
        )
    )
    rows = [json.loads(x) for x in next(priv.glob("*.answers.jsonl")).read_text().splitlines()]
    assert rows and all("question" in r and "claims" in r for r in rows)
    assert len(rows) == len({r["id"] for r in rows})  # first measured repetition only
    assert "question" not in (d / "records.jsonl").read_text()
    with pytest.raises(SystemExit, match="outside runs"):
        evalrun.cmd_run(
            type(
                "A",
                (),
                dict(
                    generator="extractive",
                    tag="p2",
                    cache="off",
                    repeat=1,
                    warmup=0,
                    private_answers=str(tmp_path / "runs" / "x"),
                ),
            )
        )
    assert Path(".gitignore").read_text().count("private_review/") >= 1
