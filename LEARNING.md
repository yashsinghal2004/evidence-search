# Learning exercises

Rule: use the **validation** split or the offline fixture only. Never the frozen test set.

## After Phase 1 â€” BM25 by hand
1. **Predict.** Without running anything: for the query `fiber intake`, which of `d03`, `d08`,
   `d09` ranks first, and why (think term frequency, document length, IDF)?
2. **Change one variable.** In `src/evidence_search/bm25.py` set `B = 0.0` (no length
   normalisation) and run `python tasks.py search`. Did the order of `d08`/`d09` change? Revert.
3. **Interpret.** Query 2 in the fixture (`paraphrase`) never retrieves the relevant `d01`. What
   would a dense model need to get right to retrieve it, and what could it get wrong?

## After Phase 3 — validation only
1. **Predict.** Pretrained MiniLM is trained on web-scale question/answer pairs, SciFact queries are
   claims. Will dense beat BM25 on validation? By how much? (Then look at `metrics.json` of the eval-dev run.)
2. **Change one variable.** Run `eval-dev` after changing `k` in `fusion.py` (RRF_K) from 60 to 10.
   Does hybrid nDCG@10 move more than 0.01? Does Recall@100 change?
3. **Interpret.** Hybrid has the best Recall@100 but worse nDCG@10 than BM25. Why can both be true,
   and which number matters for a reranker that scores the top 20?

## After Phases 4-7 - validation only (never the test set)
1. **Predict.** Rerun `rerank-dev` with `--depths 5,10`. Does nDCG@10 at depth 5 beat depth 10? Why does candidate recall cap it?
2. **Change one variable.** In `train.py` set `NEG_RANK_LO` (mine.py) from 5 to 1 and retrain D1 for one epoch. More false negatives
   or better hard negatives? Compare validation dense nDCG@10 to 0.5862.
3. **Interpret.** BM25 beat everything on validation but not on test. Re-split validation with another seed in `split.py` and
   check whether the ordering of BM25 / E / G changes. What does that say about a 121-query selection set?
