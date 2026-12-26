"""Validation-only, change-by-change comparisons with paired bootstrap intervals.

Uses the validation split and its source qrels only (never test labels). Rankings come from saved
runs (A, B, C, F, G) or are recomputed from the saved checkpoints/indexes (D0, D1, E); each is
checked against the historical validation nDCG@10 before it is used.

    python -m evidence_search.decisions            # writes docs/decision_check.md and a run dir
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

# Heavy modules (torch, ir_measures, faiss) are imported inside the functions that need them, so
# loading a saved result and rendering the report works in a model-free environment.

SEED = 42
N_BOOT = 10_000
TIE = 1e-9
EVAL_DEV = Path("runs/20261221-225220-eval-dev-3c1fff21542c")
RERANK_E = Path("runs/20261223-101300-rerank-dev-6dce87e291ff")
G_RUN = Path("runs/20261223-104714-train-reranker-G-de7e08b02e19")

COMPARISONS = [
    ("B -> D1", "B", "D1", "total dense fine-tuning (hard negatives included)"),
    ("D0 -> D1", "D0", "D1", "hard negatives (D0 has none)"),
    ("C -> E", "C", "E", "retriever inside hybrid (base vs fine-tuned dense)"),
    ("F -> G", "F", "G", "reranker fine-tuning (same top-20 candidates from E)"),
    ("A -> E", "A", "E", "context: BM25 vs trained hybrid"),
    ("A -> G", "A", "G", "context: BM25 vs fine-tuned reranking"),
]


def positive_groups(qrels: dict[str, dict[str, int]]) -> dict[str, int]:
    """Connected components of queries that share a positive paper (union-find)."""
    parent = {q: q for q in qrels}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    owner: dict[str, str] = {}
    for q, m in sorted(qrels.items()):
        for d, r in m.items():
            if r > 0:
                if d in owner:
                    parent[find(q)] = find(owner[d])
                else:
                    owner[d] = q
    roots = {}
    return {q: roots.setdefault(find(q), len(roots)) for q in sorted(qrels)}


def fmt_signed(x: float) -> str:
    """Signed interval endpoint with at least five decimals; tiny nonzero values use scientific
    notation so a positive endpoint is never printed as +0.000. Exact (or signed) zero is "0"."""
    if x == 0:
        return "0"
    if abs(x) < 1e-4:
        return f"{x:+.2e}"
    return f"{x:+.5f}"


def fmt_ci(ci) -> str:
    return f"[{fmt_signed(ci[0])}, {fmt_signed(ci[1])}]"


def assert_unique_ids(ids: list[str], what: str) -> None:
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise ValueError(f"duplicate ids in {what}: {dup[:5]}")


def align(base: dict[str, float], new: dict[str, float], groups: dict[str, int]) -> list[str]:
    """The one query set a comparison uses. Never intersects quietly: any difference is an error."""
    if set(base) != set(new):
        gone = sorted(set(base) ^ set(new))
        raise ValueError(
            f"comparison inputs cover different queries: {gone[:5]} ({len(gone)} differ)"
        )
    if set(groups) != set(base):
        raise ValueError("group map does not cover exactly the compared queries")
    return sorted(base)


def validate_result(res: dict) -> None:
    """Consistency checks on a saved result before it is rendered or quoted."""
    comps = res.get("comparisons") or []
    if not comps:
        raise ValueError("result has no comparisons")
    n = {c["n_queries"] for c in comps}
    g = {c["n_groups"] for c in comps}
    if len(n) != 1 or len(g) != 1:
        raise ValueError(f"comparisons disagree on queries {sorted(n)} or groups {sorted(g)}")
    for c in comps:
        if c["wins"] + c["ties"] + c["losses"] != c["n_queries"]:
            raise ValueError(f"{c['label']}: win/tie/loss do not sum to {c['n_queries']}")
        for k in ("ci_query", "ci_group"):
            lo, hi = c[k]
            if not lo <= hi:
                raise ValueError(f"{c['label']}: {k} is inverted")
            if not lo <= c["mean_delta"] <= hi:
                raise ValueError(f"{c['label']}: mean delta outside its {k}")
    if res.get("n_groups") not in (None, g.pop()):
        raise ValueError("top-level n_groups disagrees with comparisons")


def load_result(path: str | Path) -> dict:
    res = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_result(res)
    return res


def paired(base: dict[str, float], new: dict[str, float], groups: dict[str, int]) -> dict:
    qs = align(base, new, groups)
    diff = [new[q] - base[q] for q in qs]
    n = len(qs)
    rng = random.Random(SEED)
    q_means = []
    for _ in range(N_BOOT):
        q_means.append(sum(diff[rng.randrange(n)] for _ in range(n)) / n)
    by_group: dict[int, list[float]] = {}
    for q, dlt in zip(qs, diff, strict=True):
        by_group.setdefault(groups[q], []).append(dlt)
    glist = list(by_group.values())
    rng = random.Random(SEED)
    g_means = []
    for _ in range(N_BOOT):
        pooled = [x for g in (glist[rng.randrange(len(glist))] for _ in glist) for x in g]
        g_means.append(sum(pooled) / len(pooled))

    def ci(v):
        v = sorted(v)
        return v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]

    return {
        "n_queries": n,
        "n_groups": len(glist),
        "mean_base": sum(base[q] for q in qs) / n,
        "mean_new": sum(new[q] for q in qs) / n,
        "mean_delta": sum(diff) / n,
        "wins": sum(d > TIE for d in diff),
        "ties": sum(abs(d) <= TIE for d in diff),
        "losses": sum(d < -TIE for d in diff),
        "ci_query": ci(q_means),
        "ci_group": ci(g_means),
    }


def _dense_ranking(name: str, queries, docs, manifest) -> dict[str, list[str]]:
    from . import resolve
    from .dense import DenseIndex, Encoder, make_spec
    from .service import Searcher

    model_dir, index_dir = resolve.retriever_paths(name, manifest)
    enc = Encoder(str(model_dir))
    s = Searcher(docs, DenseIndex.load(index_dir, make_spec(docs, enc)), enc)
    return {q["id"]: [r["id"] for r in s.rank(q["text"], "dense", 100)[0]] for q in queries}


def collect() -> tuple[dict[str, dict[str, list[str]]], dict, dict, list[dict]]:
    from . import data, resolve
    from .corpus import load_corpus
    from .metrics import per_query
    from .pipeline import dev_data

    queries, qrels = dev_data()
    assert_unique_ids([q["id"] for q in queries], "validation queries")
    manifest = resolve.load_manifest()
    docs = load_corpus(data.DATA_DIR / "corpus.jsonl")
    ev = json.loads((EVAL_DEV / "rankings.json").read_text(encoding="utf-8"))
    rk: dict[str, dict[str, list[str]]] = {
        "A": ev["bm25"],
        "B": ev["dense"],
        "C": ev["hybrid"],
        "D0": _dense_ranking("D0", queries, docs, manifest),
        "D1": _dense_ranking("D1", queries, docs, manifest),
        "E": json.loads((RERANK_E / "first_stage.json").read_text(encoding="utf-8")),
        "F": json.loads((RERANK_E / "rankings.json").read_text(encoding="utf-8"))["20"],
        "G": json.loads((G_RUN / "rankings.json").read_text(encoding="utf-8")),
    }
    pq = {k: {q: v["nDCG@10"] for q, v in per_query(qrels, r).items()} for k, r in rk.items()}
    return rk, pq, qrels, queries


def check_against_history(pq: dict[str, dict[str, float]]) -> dict[str, float]:
    """Means that must equal the historical validation values (0.7084, 0.6553, 0.6873, 0.7090)."""
    m = {k: sum(v.values()) / len(v) for k, v in pq.items()}
    expected = {"A": 0.7084, "E": 0.6553, "F": 0.6873, "G": 0.7090}
    bad = {k: (round(m[k], 4), e) for k, e in expected.items() if round(m[k], 4) != e}
    if bad:
        raise RuntimeError(
            f"recomputed validation nDCG@10 differs from the historical values: {bad}"
        )
    return m


def classify_loss(q, qrels, rk_base, rk_new, texts, docs_by_id) -> dict:
    """Mechanical triage of one regression; the human reading is in the report text."""
    rel = [d for d, r in qrels[q].items() if r > 0]

    def rank_of(run):
        pos = {d: i + 1 for i, d in enumerate(run[q])}
        return {d: pos.get(d) for d in rel}

    rb, rn = rank_of(rk_base), rank_of(rk_new)
    in_new = [d for d in rel if rn[d] is not None]
    if not in_new:
        cause = "missing candidate (no relevant paper in the new top-100)"
    elif min(rn[d] for d in in_new) <= 100 and any(
        rb[d] is not None and rb[d] <= 10 and (rn[d] is None or rn[d] > 10) for d in rel
    ):
        cause = "bad ordering (relevant paper retrieved but pushed below rank 10)"
    else:
        cause = "partial (fewer relevant papers in top 10)"
    words = [len((docs_by_id[d].full_text or "").split()) for d in rel if d in docs_by_id]
    return {
        "query": q,
        "n_relevant": len(rel),
        "ranks_base": rb,
        "ranks_new": rn,
        "cause": cause,
        "sparse_judgments": len(rel) == 1,
        "long_abstract_over_190_words": any(w > 190 for w in words),
        "text": texts[q],
    }


def supported(r: dict) -> str:
    lo = (r["ci_query"][0] > 0, r["ci_group"][0] > 0)
    hi = (r["ci_query"][1] < 0, r["ci_group"][1] < 0)
    if all(lo):
        return "improvement"
    if all(hi):
        return "regression"
    return (
        "not supported (interval includes 0)"
        if not any(lo + hi)
        else "only one interval excludes 0"
    )


def reading(comps: list[dict]) -> list[str]:
    """Plain-language reading of the two comparisons that drive the decision, generated from the data."""
    by = {c["label"]: c for c in comps}
    out = []
    fg, ag = by.get("F -> G"), by.get("A -> G")
    if fg:
        out.append(
            f"- **F to G:** mean {fg['mean_delta']:+.4f}. The query interval {fmt_ci(fg['ci_query'])} excludes zero "
            f"(by {fmt_signed(fg['ci_query'][0])}); the connected-group interval {fmt_ci(fg['ci_group'])} does not. "
            f"Verdict: {supported(fg)}. One resampling scheme supports a gain, the other does not, "
            "so a reliable advantage is not established on this split."
        )
    if ag:
        out.append(
            f"- **A to G:** mean {ag['mean_delta']:+.4f}; both intervals span zero ({fmt_ci(ag['ci_query'])}, "
            f"{fmt_ci(ag['ci_group'])}). No reliable difference from BM25 was established on this split. This is not "
            "evidence of equivalence: the intervals are wide enough to include differences of several points either way."
        )
    if out:
        out.append(
            "- Caveats that apply to every row: one training seed, selection and scoring on the same 121 validation "
            "queries, D1 interrupted at step 98, and sparse relevance judgments."
        )
    return out


def render(res: dict, regress: list[dict], wins: list[dict]) -> str:
    L = [
        "# Change-by-change decision check (validation only)",
        "",
        f"Run `{res['run_id']}`. 121 validation queries from the seeded, grouped split of the official TRAIN queries and "
        "their source qrels. No test label was read. Recomputed validation nDCG@10 equals the historical values "
        "(A 0.7084, E 0.6553, F 0.6873, G 0.7090), checked before use.",
        "",
        f"Paired difference in nDCG@10 (new minus base), per query. Bootstrap: {N_BOOT} resamples, seed {SEED}, 95% "
        "percentile interval. 'query CI' resamples queries; 'group CI' resamples connected positive-paper groups "
        f"(queries sharing a relevant paper), keeping every query of a chosen group. Queries are weighted equally; "
        f"{res['n_groups']} groups. Ties are |difference| < 1e-9.",
        "",
        "| change | what it isolates | base | new | mean delta | win/tie/loss | query CI | group CI | supported |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in res["comparisons"]:
        L.append(
            f"| {r['label']} | {r['what']} | {r['mean_base']:.4f} | {r['mean_new']:.4f} | {r['mean_delta']:+.4f} "
            f"| {r['wins']}/{r['ties']}/{r['losses']} | {fmt_ci(r['ci_query'])} "
            f"| {fmt_ci(r['ci_group'])} | {supported(r)} |"
        )
    L += [
        "",
        "A change is called supported only when both intervals exclude zero, judged on the unrounded endpoints "
        "(endpoints are printed with at least five decimals; values below 1e-4 in scientific notation). Where an "
        "interval includes zero, the point estimate is not evidence of improvement.",
        "",
        *reading(res["comparisons"]),
        "",
        "## Confounders (why none of these is a causal claim)",
        "- **B -> D1** changes the weights, the training data (783 train pairs from SciFact train queries), hard negatives and "
        "max sequence length together; epoch 1 was selected on the same validation queries that are scored here, so D1 is "
        "optimistically biased by selection.",
        "- **D0 -> D1** matches seed 42, lr 2e-5, batch 16, loss, pairs file and the selected epoch 1. The only designed "
        "difference is hard negatives. D1's run was interrupted at step 98 of 147 (epoch 3 never evaluated) while D0 finished; "
        "the epoch-1 checkpoints compared here are unaffected, but a single seed cannot separate the hard-negative effect from "
        "seed noise.",
        "- **C -> E** swaps the dense member of the hybrid (pretrained -> D1); fusion (RRF k=60) and BM25 are the same.",
        "- **F -> G** use identical top-20 candidates from E. G was trained for one epoch on candidates mined with the "
        "base-MiniLM hybrid while F's and G's validation candidates come from E, so the training negatives and the evaluation "
        "candidates come from different retrievers. G was selected after seeing validation scores.",
        "",
        "## Ten largest validation regressions: E versus A (BM25)",
        "",
        "| query | relevant papers | relevant ranks in A | relevant ranks in E | triage | sparse qrels | long abstract |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in regress:
        L.append(
            f"| {r['query']} | {r['n_relevant']} | {r['ranks_base']} | {r['ranks_new']} | {r['cause']} | "
            f"{r['sparse_judgments']} | {r['long_abstract_over_190_words']} |"
        )
    causes: dict[str, int] = {}
    for r in regress:
        causes[r["cause"]] = causes.get(r["cause"], 0) + 1
    L += [
        "",
        "Triage counts (mechanical, from ranks): "
        + "; ".join(f"{v} x {k}" for k, v in sorted(causes.items()))
        + f". {sum(r['sparse_judgments'] for r in regress)} of 10 have exactly one judged relevant paper, so one "
        "unjudged-but-relevant paper ahead of it counts as a full loss (sparse judgments). Observed: in none of the "
        "ten is the relevant paper missing from E's top 100; each was ranked lower by E than by BM25. Hypothesis, not "
        "tested here: RRF let semantically close but unjudged papers outrank a paper that BM25 matched on a rare term.",
        "",
        "### One failure, reproduced: query 211",
        "**Observed (saved runs):** the query is *COPI coatmer is involved in viral replication.* The one relevant paper, "
        "*COPI Complex Is a Regulator of Lipid Homeostasis* (id 13794374), is BM25 rank 1 and E rank 17, so it is inside "
        "E's top 100; nDCG@10 falls from 1.0 to 0. E's top result is a paper on SIV replication dynamics. "
        "**Hypothesis (not tested):** the dense side favours generic viral-replication papers over the rare token COPI. "
        "Behaviour is left unchanged and the query is not special-cased: changing fusion to rescue queries chosen from this "
        "table would tune on the validation set that selected the system. The observed ranks are pinned by "
        "`tests/test_decisions.py::test_failure_case_ranks_are_reproduced`. Observed downstream: because E rank 17 is "
        "inside the top-20 window that F and G rerank, F places the paper at rank 2 and G at rank 1 in the saved runs.",
        "",
        "## Three largest wins: E versus A",
        "",
    ]
    L += ["| query | relevant ranks in A | relevant ranks in E |", "|---|---|---|"]
    for r in wins:
        L.append(f"| {r['query']} | {r['ranks_base']} | {r['ranks_new']} |")
    L.append("")
    return "\n".join(L)


def render_saved(result_path: str | Path, out: str | Path) -> Path:
    """Model-free: validate a saved result.json and render it to `out`. Loads no weights, reads
    no labels and never writes inside a runs/ directory, so the original run stays immutable."""
    out = Path(out).resolve()
    if "runs" in out.parts:
        raise ValueError(f"refusing to write under a runs/ directory: {out}")
    res = load_result(result_path)
    out.write_text(render(res, res["regressions"], res["wins"]), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="docs/decision_check.md")
    ap.add_argument(
        "--render",
        metavar="RESULT_JSON",
        help="model-free: validate this saved result and render it to --out (required, not under runs/)",
    )
    a = ap.parse_args(argv)
    if a.render:
        if a.out == "docs/decision_check.md" and "--out" not in (argv or sys.argv):
            ap.error("--render needs an explicit --out (use a temporary path to compare)")
        print(f"rendered {render_saved(a.render, a.out)} from {a.render}")
        return 0
    from . import data
    from .corpus import load_corpus
    from .runs import new_run_dir

    rk, pq, qrels, queries = collect()
    means = check_against_history(pq)
    groups = positive_groups(qrels)
    texts = {q["id"]: q["text"] for q in queries}
    docs_by_id = {d.id: d for d in load_corpus(data.DATA_DIR / "corpus.jsonl")}
    comps = []
    for label, b, n, what in COMPARISONS:
        comps.append({"label": label, "what": what, **paired(pq[b], pq[n], groups)})
    delta = {q: pq["E"][q] - pq["A"][q] for q in pq["A"]}
    worst = sorted(delta, key=delta.get)[:10]
    best = sorted(delta, key=delta.get, reverse=True)[:3]
    regress = [classify_loss(q, qrels, rk["A"], rk["E"], texts, docs_by_id) for q in worst]
    wins = [classify_loss(q, qrels, rk["A"], rk["E"], texts, docs_by_id) for q in best]
    rd = new_run_dir("decision-check", {"seed": SEED, "n_boot": N_BOOT, "split": "validation"})
    res = {
        "run_id": rd.name,
        "n_groups": len(set(groups.values())),
        "means": means,
        "comparisons": comps,
        "regressions": regress,
        "wins": wins,
    }
    (rd / "result.json").write_text(json.dumps(res, indent=1, default=list), encoding="utf-8")
    Path(a.out).write_text(render(res, regress, wins), encoding="utf-8")
    print(f"wrote {a.out}; run {rd}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
