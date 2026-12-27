"""RAGAS-style component metrics for the answer pipeline, computed locally with no hosted judge.

  context_recall      gold supporting documents present in the passages offered to the generator
  context_precision   average precision of the offered passages (gold passages ranked early)
  faithfulness        released claims whose cited text an NLI judge says entails the claim
  answer_relevancy    cosine similarity of the question and each released claim (MiniLM embeddings)
  citation_precision  cited documents that are gold documents
  citation_recall     gold documents that are cited

How to read them:
  * The judge (NLI) is a different kind of model from the heuristic verifier, so faithfulness is
    an independent check of the heuristic's releases. With `--verifier nli*` the verifier and the
    judge are the same weights: then faithfulness is NOT independent and the report says so.
  * Gold labels come from the case file (`supporting_doc_ids`). The development set is
    author-written and unreviewed; a reviewed held-out set goes through `evalrun --reviewed-set`,
    whose cases this module reads in the same format. Numbers here compare configurations;
    they are not an estimate of quality on real questions.
  * Faithfulness is undefined (None, not 1.0) when no claim was released.

    python -m evidence_search.rag.ragmetrics [--generator extractive|provider] [--verifier V]
        [--cases evals/answer/dev.jsonl] [--no-judge] [--no-embed] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

from ..corpus import load_corpus
from ..service import Searcher
from . import generators, passages
from .evalrun import EVAL_DIR, run_case, verifier_by_name


def _doc(pid: str) -> str:
    return pid.split("#", 1)[0]


def average_precision(offered_docs: list[str], gold: set[str]) -> float:
    hits, total = 0, 0.0
    for k, d in enumerate(offered_docs, 1):
        if d in gold:
            hits += 1
            total += hits / k
    return total / hits if hits else 0.0


def score_case(rec: dict, case: dict, judge=None, embedder=None) -> dict:
    gold = set(case.get("supporting_doc_ids") or [])
    offered = [_doc(p) for p in rec.get("passage_ids_sent", [])]
    priv = rec.get("_private") or {}
    claims = priv.get("claims", [])
    cited = {_doc(c["passage_id"]) for cl in claims for c in cl["citations"]}
    out: dict = {"id": rec["id"], "status": rec["status"], "n_claims": len(claims)}
    if gold:
        out["context_recall"] = len(gold & set(offered)) / len(gold)
        out["context_precision"] = average_precision(offered, gold)
        if claims:
            out["citation_precision"] = len(cited & gold) / len(cited) if cited else 0.0
            out["citation_recall"] = len(cited & gold) / len(gold)
    if claims and judge is not None:
        ok = [
            judge.probs(cl["text"], [c["quote"] for c in cl["citations"]]).entailment >= 0.5
            for cl in claims
        ]
        out["faithfulness"] = sum(ok) / len(ok)
    if claims and embedder is not None:
        vecs = embedder.encode([priv["question"], *[cl["text"] for cl in claims]])
        q, cs = vecs[0], vecs[1:]
        out["answer_relevancy"] = float(statistics.mean(float(q @ v) for v in cs))
    return out


def aggregate(rows: list[dict]) -> dict:
    agg: dict = {"cases": len(rows)}
    for k in (
        "context_recall",
        "context_precision",
        "faithfulness",
        "answer_relevancy",
        "citation_precision",
        "citation_recall",
    ):
        vals = [r[k] for r in rows if k in r]
        agg[k] = {"mean": statistics.mean(vals) if vals else None, "n": len(vals)}
    return agg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--generator", choices=("extractive", "provider"), default="extractive")
    ap.add_argument("--verifier", choices=("heuristic", "nli", "nli-tolerant"), default="heuristic")
    ap.add_argument("--cases", default=str(EVAL_DIR / "dev.jsonl"))
    ap.add_argument("--corpus", default=str(EVAL_DIR / "corpus.jsonl"))
    ap.add_argument("--no-judge", action="store_true", help="skip NLI faithfulness")
    ap.add_argument("--no-embed", action="store_true", help="skip embedding answer relevancy")
    ap.add_argument("--json")
    a = ap.parse_args(argv)

    docs_list = load_corpus(Path(a.corpus))
    docs = {d.id: d for d in docs_list}
    snapshot = passages.snapshot_id(docs_list)
    cases = [
        json.loads(x) for x in Path(a.cases).read_text(encoding="utf-8").splitlines() if x.strip()
    ]
    if a.generator == "provider":
        gen = generators.ProviderGenerator.from_env()
        if gen is None:
            raise SystemExit("BLOCKED: set EVIDENCE_GENERATOR_URL and EVIDENCE_GENERATOR_MODEL")
    else:
        gen = generators.ExtractiveGenerator(generators.DocFreq(docs_list))
    ver = verifier_by_name(a.verifier)
    judge = embedder = None
    if not a.no_judge:
        from .nli import NliSupportVerifier

        judge = NliSupportVerifier()
    if not a.no_embed:
        from ..dense import Encoder

        embedder = Encoder()
    searcher = Searcher(docs_list)
    rows = []
    for c in cases:
        rec = run_case(c, searcher, docs, snapshot, gen, ver, False)
        rows.append(score_case(rec, c, judge, embedder))
    answerable = [r for r, c in zip(rows, cases, strict=True) if c.get("answerable")]
    result = {
        "generator": gen.id,
        "verifier": ver.id,
        "faithfulness_independent": not a.verifier.startswith("nli"),
        "cases_file": a.cases,
        "provenance": "author-written, unreviewed development set (not real-world quality)",
        "answerable": aggregate(answerable),
        "per_case": rows,
    }
    print(json.dumps({k: v for k, v in result.items() if k != "per_case"}, indent=2))
    if a.json:
        Path(a.json).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
