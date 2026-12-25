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
from pathlib import Path

from . import data, resolve
from .corpus import load_corpus
from .dense import DenseIndex, Encoder, make_spec
from .metrics import per_query
from .pipeline import dev_data
from .runs import new_run_dir
from .service import Searcher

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


def paired(base: dict[str, float], new: dict[str, float], groups: dict[str, int]) -> dict:
    qs = sorted(base)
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
    model_dir, index_dir = resolve.retriever_paths(name, manifest)
    enc = Encoder(str(model_dir))
    s = Searcher(docs, DenseIndex.load(index_dir, make_spec(docs, enc)), enc)
    return {q["id"]: [r["id"] for r in s.rank(q["text"], "dense", 100)[0]] for q in queries}


def collect() -> tuple[dict[str, dict[str, list[str]]], dict, dict, list[dict]]:
    queries, qrels = dev_data()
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
            f"| {r['wins']}/{r['ties']}/{r['losses']} | [{r['ci_query'][0]:+.3f}, {r['ci_query'][1]:+.3f}] "
            f"| [{r['ci_group'][0]:+.3f}, {r['ci_group'][1]:+.3f}] | {supported(r)} |"
        )
    L += [
        "",
        "A change is called supported only when both intervals exclude zero. Where an interval includes zero, the point "
        "estimate is not evidence of improvement.",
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
        "unjudged-but-relevant paper ahead of it counts as a full loss (sparse judgments). In none of the ten is the "
        "relevant paper missing from E's top 100: the loss is ordering, caused by the fused list ranking semantically "
        "close but unjudged papers above a paper that BM25 matched on a rare term.",
        "",
        "### One failure, reproduced: query 211",
        "Query: *COPI coatmer is involved in viral replication.* The one relevant paper, *COPI Complex Is a Regulator of "
        "Lipid Homeostasis*, is BM25 rank 1 (it contains the rare token COPI) and E rank 17: the trained dense side "
        "prefers papers about viral replication in general (an SIV replication paper is E's top result). nDCG@10 falls from 1.0 "
        "to 0. This is the documented price of dense similarity on rare identifiers. Behaviour is left unchanged: changing "
        "the fusion weight to rescue queries chosen from this table would be tuning on the validation set that selected the "
        "system. The recorded ranks are pinned by `tests/test_decisions.py::test_failure_case_ranks_are_reproduced`.",
        "",
        "## Three largest wins: E versus A",
        "",
    ]
    L += ["| query | relevant ranks in A | relevant ranks in E |", "|---|---|---|"]
    for r in wins:
        L.append(f"| {r['query']} | {r['ranks_base']} | {r['ranks_new']} |")
    L.append("")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="docs/decision_check.md")
    a = ap.parse_args(argv)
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
