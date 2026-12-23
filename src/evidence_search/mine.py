"""Training-pair construction. Uses TRAIN-split queries and TRAIN positives only.

One (query, positive, hard negative) triple per positive judgment. Hard negatives come from a
frozen first stage (RRF of BM25 and the ORIGINAL dense model), ranks 5-50, after removing:
  * every known positive of the query,
  * documents whose text duplicates a positive's or whose title+text is a near-copy (token
    Jaccard >= 0.9) of one,
  * documents already used as this query's negative.
Unjudged documents may in fact be relevant (false negatives): this is documented risk, not removed.
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

from . import data
from .corpus import load_qrels
from .pipeline import INDEX_DIR, load_searcher
from .split import load_split
from .tokenize import tokenize

SEED = 42
NEG_RANK_LO, NEG_RANK_HI = 5, 50
NEAR_COPY = 0.9
PAIRS_PATH = Path("artifacts/train/pairs.jsonl")


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def mine(searcher, queries, qrels, seed: int = SEED) -> tuple[list[dict], dict]:
    rng = random.Random(seed)
    toks = {}

    def tk(d):
        if d not in toks:
            toks[d] = set(tokenize(searcher.docs[d].full_text))
        return toks[d]

    stats = Counter()
    rows = []
    for q in queries:
        positives = [d for d, r in qrels.get(q["id"], {}).items() if r > 0]
        if not positives:
            stats["queries_without_positive"] += 1
            continue
        cand, _ = searcher.rank(q["text"], "hybrid", 50)
        ranked = [(i + 1, r["id"]) for i, r in enumerate(cand)]
        pos_set = set(positives)
        pos_text = {searcher.docs[d].text.strip() for d in positives}
        used = set()
        for pos in positives:
            pool = []
            for rank, d in ranked:
                if not NEG_RANK_LO <= rank <= NEG_RANK_HI:
                    continue
                if d in pos_set:
                    stats["removed_known_positive"] += 1
                elif searcher.docs[d].text.strip() in pos_text:
                    stats["removed_duplicate_text"] += 1
                elif any(_jaccard(tk(d), tk(p)) >= NEAR_COPY for p in positives):
                    stats["removed_near_copy"] += 1
                elif d in used:
                    stats["removed_already_used"] += 1
                else:
                    pool.append((rank, d))
            if pool:
                rank, neg = rng.choice(pool)
                used.add(neg)
                stats["negatives_from_rank_5_50"] += 1
                src_ranks = cand[rank - 1]["source_ranks"]
            else:  # fallback: random non-positive document
                neg = rng.choice([d for d in searcher.docs if d not in pos_set])
                rank, src_ranks = None, {}
                stats["fallback_random_negative"] += 1
            rows.append(
                {
                    "query_id": q["id"],
                    "query": q["text"],
                    "positive_id": pos,
                    "negative_id": neg,
                    "negative_fused_rank": rank,
                    "negative_source_ranks": src_ranks,
                    "query_positive_ids": positives,
                }
            )
            stats["pairs"] += 1
    stats["queries"] = len(queries)
    return rows, dict(stats)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    d = data.DATA_DIR
    split = load_split(d)
    train_ids = set(split["train_ids"])  # validation queries are never mined
    queries = [q for q in data._read_jsonl(d / "train_queries.jsonl") if q["id"] in train_ids]
    qrels = {q: m for q, m in load_qrels(d / "train_qrels.tsv").items() if q in train_ids}
    searcher = load_searcher(index_dir=INDEX_DIR)
    rows, stats = mine(searcher, queries, qrels)
    PAIRS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(PAIRS_PATH, "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    sample = random.Random(1).sample(rows, 5)
    (PAIRS_PATH.parent / "mining_stats.json").write_text(
        json.dumps({"stats": stats, "inspect_sample": sample}, indent=2), encoding="utf-8"
    )
    print(json.dumps(stats, indent=1))
    for r in sample[:3]:
        print(
            f"\nQ[{r['query_id']}] {r['query'][:100]}\n  POS {r['positive_id']}: "
            f"{searcher.docs[r['positive_id']].title[:80]}\n  NEG {r['negative_id']} "
            f"(rank {r['negative_fused_rank']}): {searcher.docs[r['negative_id']].title[:80]}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
