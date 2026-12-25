import json
from pathlib import Path

import pytest

pytest.importorskip("ir_measures")  # ML environment only
from evidence_search import decisions  # noqa: E402


def test_positive_groups_link_queries_sharing_a_relevant_paper():
    qrels = {
        "a": {"d1": 1},
        "b": {"d1": 1, "d2": 1},
        "c": {"d2": 1},
        "d": {"d9": 1},
        "e": {"d1": 0},
    }
    g = decisions.positive_groups(qrels)
    assert g["a"] == g["b"] == g["c"]
    assert len({g["a"], g["d"], g["e"]}) == 3  # zero-grade judgments do not link


def test_paired_bootstrap_is_deterministic_and_counts_wins():
    base = {f"q{i}": 0.0 for i in range(20)}
    new = {q: (1.0 if i < 12 else 0.0) for i, q in enumerate(base)}
    new["q19"] = -0.0  # tie
    groups = {q: i for i, q in enumerate(base)}
    r1, r2 = decisions.paired(base, new, groups), decisions.paired(base, new, groups)
    assert r1 == r2
    assert (r1["wins"], r1["ties"], r1["losses"]) == (12, 8, 0)
    assert r1["mean_delta"] == pytest.approx(0.6)
    assert r1["ci_query"][0] > 0


def test_grouped_interval_is_wider_when_wins_cluster():
    base = {f"q{i}": 0.0 for i in range(40)}
    new = {q: (1.0 if i < 20 else 0.0) for i, q in enumerate(base)}
    independent = {q: i for i, q in enumerate(base)}
    clustered = {q: i // 10 for i, q in enumerate(base)}  # four big groups
    a = decisions.paired(base, new, independent)["ci_group"]
    b = decisions.paired(base, new, clustered)["ci_group"]
    assert (b[1] - b[0]) > (a[1] - a[0])


def test_supported_requires_both_intervals():
    mk = lambda q, g: {"ci_query": q, "ci_group": g}  # noqa: E731
    assert decisions.supported(mk((0.01, 0.05), (0.01, 0.05))) == "improvement"
    assert "only one" in decisions.supported(mk((0.0001, 0.05), (-0.004, 0.05)))
    assert "not supported" in decisions.supported(mk((-0.01, 0.05), (-0.02, 0.05)))


A = Path("runs/20261221-225220-eval-dev-3c1fff21542c/rankings.json")
E = Path("runs/20261223-101300-rerank-dev-6dce87e291ff/first_stage.json")


@pytest.mark.skipif(not (A.exists() and E.exists()), reason="BLOCKED: saved validation runs absent")
def test_failure_case_ranks_are_reproduced():
    a = json.loads(A.read_text(encoding="utf-8"))["bm25"]["211"]
    e = json.loads(E.read_text(encoding="utf-8"))["211"]
    assert a.index("13794374") + 1 == 1
    assert e.index("13794374") + 1 == 17
