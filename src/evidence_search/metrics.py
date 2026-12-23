"""Shared evaluation code (ir_measures / pytrec_eval backend) used by every experiment.

Policy:
  * Primary: nDCG@10. Supporting: Recall@10, RR@10 (MRR), Recall@100 (first-stage coverage).
  * Every judged query is in the denominator; a query with no retrieved documents scores 0.
  * Documents absent from the qrels are treated as non-relevant (unjudged != irrelevant, so
    scores are a lower bound on true quality; this is a known limitation of SciFact).
  * Only queries that have at least one judgment are scored; extra run queries are ignored.
  * A ranking with duplicate doc IDs is rejected. Unique integer ranks are assigned from list
    order (the caller's order, already tie-broken deterministically) via descending synthetic
    scores, so the evaluation library never re-breaks ties on its own.
"""

from __future__ import annotations

import ir_measures
from ir_measures import RR, R, nDCG

MEASURES = {"nDCG@10": nDCG @ 10, "Recall@10": R @ 10, "MRR@10": RR @ 10, "Recall@100": R @ 100}

Run = dict[str, list[str]]  # query id -> ranked doc ids (best first)


def _validate_run(run: Run) -> None:
    for qid, docs in run.items():
        if len(set(docs)) != len(docs):
            raise ValueError(f"query {qid}: ranking contains duplicate document ids")
        if any(not isinstance(d, str) for d in docs):
            raise ValueError(f"query {qid}: document ids must be strings")


def per_query(
    qrels: dict[str, dict[str, int]], run: Run, measures: dict | None = None
) -> dict[str, dict[str, float]]:
    """Per-query scores for every judged query (missing/empty rankings score 0)."""
    measures = measures or MEASURES
    _validate_run(run)
    judged = {q for q, m in qrels.items() if m}
    qrel_rows = [ir_measures.Qrel(q, d, r) for q, m in qrels.items() for d, r in m.items()]
    scored = []
    for q in judged:
        docs = run.get(q, [])
        n = len(docs)
        scored += [ir_measures.ScoredDoc(q, d, float(n - i)) for i, d in enumerate(docs)]
    out = {q: {name: 0.0 for name in measures} for q in judged}
    name_of = {str(m): n for n, m in measures.items()}
    for row in ir_measures.iter_calc(list(measures.values()), qrel_rows, scored):
        out[row.query_id][name_of[str(row.measure)]] = float(row.value)
    return out


def evaluate(
    qrels: dict[str, dict[str, int]], run: Run, measures: dict | None = None
) -> dict[str, float]:
    pq = per_query(qrels, run, measures)
    names = next(iter(pq.values())).keys() if pq else []
    return {n: sum(v[n] for v in pq.values()) / len(pq) for n in names}
