import json
from pathlib import Path

import pytest

from evidence_search import decisions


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
F20 = Path("runs/20261223-101300-rerank-dev-6dce87e291ff/rankings.json")
G_RUN = Path("runs/20261223-104714-train-reranker-G-de7e08b02e19/rankings.json")


@pytest.mark.skipif(
    not (A.exists() and E.exists() and F20.exists() and G_RUN.exists()),
    reason="BLOCKED: saved validation runs absent",
)
def test_failure_case_ranks_are_reproduced():
    a = json.loads(A.read_text(encoding="utf-8"))["bm25"]["211"]
    e = json.loads(E.read_text(encoding="utf-8"))["211"]
    assert a.index("13794374") + 1 == 1
    assert e.index("13794374") + 1 == 17
    f = json.loads(F20.read_text(encoding="utf-8"))["20"]["211"]
    g = json.loads(G_RUN.read_text(encoding="utf-8"))["211"]
    assert (f.index("13794374") + 1, g.index("13794374") + 1) == (2, 1)


# ---- rendering of intervals (regression: a lower bound of +0.000453746 printed as "+0.000") ----

FG = {
    "label": "F -> G",
    "what": "reranker fine-tuning",
    "n_queries": 121,
    "n_groups": 68,
    "mean_base": 0.6873,
    "mean_new": 0.7090,
    "mean_delta": 0.0217,
    "wins": 15,
    "ties": 94,
    "losses": 12,
    "ci_query": [0.0004537459611750316, 0.045215768764733884],
    "ci_group": [-0.004158543509685398, 0.04891703428149941],
}


def _render_one(row):
    res = {"run_id": "x-decision-check-y", "n_groups": 68, "comparisons": [row]}
    return decisions.render(res, [], [])


def test_tiny_positive_lower_bound_is_not_rendered_as_zero():
    table = [ln for ln in _render_one(FG).splitlines() if ln.startswith("| F -> G")][0]
    assert "+0.000]" not in table and "[+0.000," not in table
    assert "[+0.00045," in table  # the real endpoint is visible
    assert "only one interval excludes 0" in table  # verdict comes from unrounded values


@pytest.mark.parametrize(
    "x,expected",
    [
        (0.0, "0"),
        (-0.0, "0"),
        (0.0004537, "+0.00045"),
        (-0.0000123, "-1.23e-05"),
        (0.04521577, "+0.04522"),
        (-0.1187428, "-0.11874"),
        (1e-4, "+0.00010"),
    ],
)
def test_signed_formatting_has_adaptive_precision_and_no_signed_zero(x, expected):
    assert decisions.fmt_signed(x) == expected


@pytest.mark.parametrize(
    "q,g,verdict",
    [
        ((1e-9, 0.05), (1e-9, 0.05), "improvement"),  # tiny but strictly positive
        ((-0.05, -1e-9), (-0.05, -1e-9), "regression"),
        ((0.0, 0.05), (0.0, 0.05), "not supported"),  # an endpoint at exactly zero is not support
        ((0.0, 0.05), (0.01, 0.05), "only one"),
        ((0.01, 0.05), (-0.01, 0.05), "only one"),  # disagreement
        ((-0.01, 0.01), (-0.02, 0.02), "not supported"),  # crossing zero
        ((0.01, 0.05), (-0.05, -0.01), "only one"),  # opposite signs
    ],
)
def test_verdict_uses_unrounded_endpoints(q, g, verdict):
    assert verdict in decisions.supported({"ci_query": q, "ci_group": g})


# ---- comparison inputs, saved-result validation, model-free rendering ----


def test_paired_refuses_missing_observations_instead_of_intersecting():
    base = {"q1": 0.1, "q2": 0.2, "q3": 0.3}
    new = {"q1": 0.1, "q2": 0.4}
    with pytest.raises(ValueError, match="different queries"):
        decisions.paired(base, new, {"q1": 0, "q2": 1, "q3": 2})


def test_paired_refuses_a_group_map_that_misses_queries():
    base = {"q1": 0.1, "q2": 0.2}
    with pytest.raises(ValueError, match="group map"):
        decisions.paired(base, dict(base), {"q1": 0})


def test_duplicate_query_ids_are_an_error():
    with pytest.raises(ValueError, match="duplicate"):
        decisions.assert_unique_ids(["a", "b", "a"], "validation queries")
    decisions.assert_unique_ids(["a", "b"], "validation queries")


def test_wins_ties_losses_reconcile_with_query_count():
    base = {f"q{i}": 0.5 for i in range(10)}
    new = dict(base)
    new["q0"], new["q1"] = 0.9, 0.1
    r = decisions.paired(base, new, {q: i for i, q in enumerate(base)})
    assert (r["wins"], r["ties"], r["losses"]) == (1, 8, 1)
    assert r["wins"] + r["ties"] + r["losses"] == r["n_queries"] == 10


SAVED = Path("runs/20261224-160344-decision-check-4e44b146f98a/result.json")


def _good():
    return {"n_groups": 68, "comparisons": [dict(FG)], "regressions": [], "wins": []}


def test_validate_result_accepts_a_consistent_result_and_rejects_broken_ones():
    decisions.validate_result(_good())
    bad = _good()
    bad["comparisons"][0]["wins"] = 99
    with pytest.raises(ValueError, match="do not sum"):
        decisions.validate_result(bad)
    bad = _good()
    bad["comparisons"][0]["ci_query"] = [0.05, 0.001]
    with pytest.raises(ValueError, match="inverted"):
        decisions.validate_result(bad)
    bad = _good()
    bad["comparisons"].append({**FG, "label": "x", "n_queries": 120, "wins": 14})
    with pytest.raises(ValueError, match="disagree"):
        decisions.validate_result(bad)


def test_render_saved_is_model_free_and_refuses_to_write_into_runs(tmp_path):
    src = tmp_path / "result.json"
    src.write_text(json.dumps({**_good(), "run_id": "t-decision-check-x"}), encoding="utf-8")
    out = decisions.render_saved(src, tmp_path / "out.md")
    text = out.read_text(encoding="utf-8")
    assert "F -> G" in text and "+0.00045" in text
    with pytest.raises(ValueError, match="runs/"):
        decisions.render_saved(src, Path("runs") / "x" / "out.md")


def test_decisions_module_imports_no_ml_stack():
    import subprocess
    import sys

    code = (
        "import sys, evidence_search.decisions as d;"
        "heavy=('torch','ir_measures','faiss','sentence_transformers');"
        "bad=[m for m in heavy if m in sys.modules];"
        "sys.exit(1 if bad else 0)"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


@pytest.mark.skipif(not SAVED.exists(), reason="BLOCKED: saved decision-check run absent")
def test_saved_result_covers_121_queries_in_68_groups_and_renders_unambiguously(tmp_path):
    res = decisions.load_result(SAVED)
    assert {c["n_queries"] for c in res["comparisons"]} == {121}
    assert {c["n_groups"] for c in res["comparisons"]} == {68}
    out = decisions.render_saved(SAVED, tmp_path / "r.md").read_text(encoding="utf-8")
    fg = [ln for ln in out.splitlines() if ln.startswith("| F -> G")][0]
    assert "+0.00045" in fg and "[+0.000," not in fg and "only one interval excludes 0" in fg
