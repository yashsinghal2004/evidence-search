import pytest

pytest.importorskip("ir_measures")

import math
import re
from pathlib import Path

import pytest

from evidence_search import data, split
from evidence_search.metrics import evaluate, per_query

# ---------- hand-calculated metric tests ----------
Q1 = {"q": {"rel": 1}}


def test_one_relevant_at_rank_2():
    m = evaluate(Q1, {"q": ["x", "rel", "y"]})
    assert m["MRR@10"] == pytest.approx(0.5)
    assert m["Recall@10"] == pytest.approx(1.0)
    assert m["nDCG@10"] == pytest.approx(1 / math.log2(3))  # 0.63093


def test_two_relevant_one_found():
    m = evaluate({"q": {"a": 1, "b": 1}}, {"q": ["a", "z"]})
    assert m["Recall@10"] == pytest.approx(0.5)


def test_empty_ranking_scores_zero_and_stays_in_denominator():
    qrels = {"q1": {"a": 1}, "q2": {"b": 1}}
    pq = per_query(qrels, {"q1": ["a"]})  # q2 retrieved nothing / missing from run
    assert pq["q2"]["nDCG@10"] == 0.0
    assert evaluate(qrels, {"q1": ["a"], "q2": []})["nDCG@10"] == pytest.approx(0.5)


def test_duplicate_ids_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        evaluate(Q1, {"q": ["a", "a"]})


def test_recall_at_10_ignores_rank_beyond_10():
    run = {"q": [f"n{i}" for i in range(10)] + ["rel"]}
    m = evaluate(Q1, run)
    assert m["Recall@10"] == 0.0 and m["Recall@100"] == 1.0


def test_run_order_not_reranked_by_library():
    # equal "scores" must not be re-tie-broken: list order is the ranking
    assert evaluate(Q1, {"q": ["rel", "x"]})["MRR@10"] == 1.0
    assert evaluate(Q1, {"q": ["x", "rel"]})["MRR@10"] == 0.5


# ---------- split tests ----------
def _queries(n):
    return [{"id": str(i), "text": f"unique query number {i} alpha{i}"} for i in range(n)]


def test_split_is_deterministic_and_disjoint():
    qs = _queries(100)
    qrels = {q["id"]: {f"d{q['id']}": 1} for q in qs}
    a, b = split.make_split(qs, qrels), split.make_split(list(reversed(qs)), qrels)
    assert a["val_ids"] == b["val_ids"] and not set(a["val_ids"]) & set(a["train_ids"])
    assert abs(len(a["val_ids"]) - 15) <= 3
    assert split.audit_split(a, qs, qrels)["errors"] == []


def test_groups_with_shared_positive_or_same_text_stay_together():
    qs = _queries(60)
    qs[1]["text"] = qs[0]["text"].upper() + "!"  # same normalised text
    qrels = {q["id"]: {f"d{q['id']}": 1} for q in qs}
    qrels["3"] = {"shared": 1}
    qrels["4"] = {"shared": 1}
    for seed in range(20):
        sp = split.make_split(qs, qrels, seed=seed)
        v = set(sp["val_ids"])
        assert ("0" in v) == ("1" in v) and ("3" in v) == ("4" in v)


def test_audit_detects_contamination():
    qs = _queries(10)
    qrels = {q["id"]: {f"d{q['id']}": 1} for q in qs}
    bad = {"train_ids": [q["id"] for q in qs[:8]], "val_ids": ["7", "8", "9"]}  # 7 in both
    assert any("both" in e for e in split.audit_split(bad, qs, qrels)["errors"])
    qs2 = _queries(10)
    qs2[9]["text"] = qs2[0]["text"]
    qr2 = {q["id"]: {f"d{q['id']}": 1} for q in qs2}
    leak = {"train_ids": [q["id"] for q in qs2[:9]], "val_ids": ["9"]}
    assert any("identical" in e for e in split.audit_split(leak, qs2, qr2)["errors"])
    qr3 = {q["id"]: {"same": 1} for q in qs}
    sh = {"train_ids": [q["id"] for q in qs[:9]], "val_ids": ["9"]}
    assert any("shared across" in e for e in split.audit_split(sh, qs, qr3)["errors"])
    missing = {"train_ids": [q["id"] for q in qs[:8]], "val_ids": ["8"]}
    assert any("cover" in e for e in split.audit_split(missing, qs, qrels)["errors"])


# ---------- data validation tests (synthetic mini dataset) ----------
def _mini(tmp_path, qrel_lines, n_docs=2):
    import json

    (tmp_path / "corpus.jsonl").write_text(
        "".join(
            json.dumps({"id": f"d{i}", "title": "t", "text": "x"}) + "\n" for i in range(n_docs)
        )
    )
    (tmp_path / "train_queries.jsonl").write_text(json.dumps({"id": "q1", "text": "a"}) + "\n")
    (tmp_path / "test_queries.jsonl").write_text(json.dumps({"id": "t1", "text": "b"}) + "\n")
    (tmp_path / "train_qrels.tsv").write_text(qrel_lines)
    man = {
        "sha256": {
            f: data.sha256_file(tmp_path / f)
            for f in (
                "corpus.jsonl",
                "train_queries.jsonl",
                "train_qrels.tsv",
                "test_queries.jsonl",
            )
        }
    }
    (tmp_path / "manifest.json").write_text(json.dumps(man))
    return data.validate(tmp_path)


def test_validate_flags_invalid_qrels_and_counts(tmp_path):
    problems = _mini(tmp_path, "q1\tnope\t1\nqX\td0\t1\n")
    text = "\n".join(problems)
    assert "unknown documents" in text and "unknown queries" in text
    assert "docs: expected 5183" in text


def test_validate_detects_tampering(tmp_path):
    _mini(tmp_path, "q1\td0\t1\n")
    (tmp_path / "corpus.jsonl").write_text("{}\n")
    assert any("sha256" in p for p in data.validate(tmp_path))


def test_validate_flags_missing_queries(tmp_path):
    assert any("no judgments" in p for p in _mini(tmp_path, ""))


# ---------- no test-label access outside the final evaluator ----------
def test_test_qrels_only_referenced_in_final_evaluator():
    src = Path(__file__).resolve().parents[1] / "src" / "evidence_search"
    allowed = {"final_eval.py", "data.py"}  # data.py only loads test QUERY text
    for f in src.glob("*.py"):
        body = f.read_text(encoding="utf-8")
        if f.name not in allowed:
            assert "scifact/test" not in body, f"{f.name} references the test split"
    data_body = (src / "data.py").read_text(encoding="utf-8")
    assert not re.search(r"test\.qrels_iter", data_body), "data.py must not read test qrels"
