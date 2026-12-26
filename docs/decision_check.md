# Change-by-change decision check (validation only)

Run `20261224-160344-decision-check-4e44b146f98a`. 121 validation queries from the seeded, grouped split of the official TRAIN queries and their source qrels. No test label was read. Recomputed validation nDCG@10 equals the historical values (A 0.7084, E 0.6553, F 0.6873, G 0.7090), checked before use.

Paired difference in nDCG@10 (new minus base), per query. Bootstrap: 10000 resamples, seed 42, 95% percentile interval. 'query CI' resamples queries; 'group CI' resamples connected positive-paper groups (queries sharing a relevant paper), keeping every query of a chosen group. Queries are weighted equally; 68 groups. Ties are |difference| < 1e-9.

| change | what it isolates | base | new | mean delta | win/tie/loss | query CI | group CI | supported |
|---|---|---|---|---|---|---|---|---|
| B -> D1 | total dense fine-tuning (hard negatives included) | 0.5837 | 0.5862 | +0.0024 | 11/96/14 | [-0.01856, +0.02436] | [-0.02109, +0.02525] | not supported (interval includes 0) |
| D0 -> D1 | hard negatives (D0 has none) | 0.5771 | 0.5862 | +0.0091 | 16/95/10 | [-0.01338, +0.03303] | [-0.01481, +0.03325] | not supported (interval includes 0) |
| C -> E | retriever inside hybrid (base vs fine-tuned dense) | 0.6473 | 0.6553 | +0.0080 | 11/105/5 | [-0.00807, +0.02390] | [-0.00870, +0.02455] | not supported (interval includes 0) |
| F -> G | reranker fine-tuning (same top-20 candidates from E) | 0.6873 | 0.7090 | +0.0217 | 15/94/12 | [+0.00045, +0.04522] | [-0.00416, +0.04892] | only one interval excludes 0 |
| A -> E | context: BM25 vs trained hybrid | 0.7084 | 0.6553 | -0.0531 | 19/72/30 | [-0.10448, -0.00466] | [-0.11874, +0.01120] | only one interval excludes 0 |
| A -> G | context: BM25 vs fine-tuned reranking | 0.7084 | 0.7090 | +0.0006 | 21/82/18 | [-0.03692, +0.03840] | [-0.04103, +0.04050] | not supported (interval includes 0) |

A change is called supported only when both intervals exclude zero, judged on the unrounded endpoints (endpoints are printed with at least five decimals; values below 1e-4 in scientific notation). Where an interval includes zero, the point estimate is not evidence of improvement.

- **F to G:** mean +0.0217. The query interval [+0.00045, +0.04522] excludes zero (by +0.00045); the connected-group interval [-0.00416, +0.04892] does not. Verdict: only one interval excludes 0. One resampling scheme supports a gain, the other does not, so a reliable advantage is not established on this split.
- **A to G:** mean +0.0006; both intervals span zero ([-0.03692, +0.03840], [-0.04103, +0.04050]). No reliable difference from BM25 was established on this split. This is not evidence of equivalence: the intervals are wide enough to include differences of several points either way.
- Caveats that apply to every row: one training seed, selection and scoring on the same 121 validation queries, D1 interrupted at step 98, and sparse relevance judgments.

## Confounders (why none of these is a causal claim)
- **B -> D1** changes the weights, the training data (783 train pairs from SciFact train queries), hard negatives and max sequence length together; epoch 1 was selected on the same validation queries that are scored here, so D1 is optimistically biased by selection.
- **D0 -> D1** matches seed 42, lr 2e-5, batch 16, loss, pairs file and the selected epoch 1. The only designed difference is hard negatives. D1's run was interrupted at step 98 of 147 (epoch 3 never evaluated) while D0 finished; the epoch-1 checkpoints compared here are unaffected, but a single seed cannot separate the hard-negative effect from seed noise.
- **C -> E** swaps the dense member of the hybrid (pretrained -> D1); fusion (RRF k=60) and BM25 are the same.
- **F -> G** use identical top-20 candidates from E. G was trained for one epoch on candidates mined with the base-MiniLM hybrid while F's and G's validation candidates come from E, so the training negatives and the evaluation candidates come from different retrievers. G was selected after seeing validation scores.

## Ten largest validation regressions: E versus A (BM25)

| query | relevant papers | relevant ranks in A | relevant ranks in E | triage | sparse qrels | long abstract |
|---|---|---|---|---|---|---|
| 1364 | 1 | {'8290953': 1} | {'8290953': 11} | bad ordering (relevant paper retrieved but pushed below rank 10) | True | True |
| 1258 | 1 | {'12040627': 1} | {'12040627': 13} | bad ordering (relevant paper retrieved but pushed below rank 10) | True | False |
| 211 | 1 | {'13794374': 1} | {'13794374': 17} | bad ordering (relevant paper retrieved but pushed below rank 10) | True | True |
| 1157 | 1 | {'12584053': 1} | {'12584053': 6} | partial (fewer relevant papers in top 10) | True | True |
| 895 | 1 | {'18750453': 2} | {'18750453': 13} | bad ordering (relevant paper retrieved but pushed below rank 10) | True | True |
| 1309 | 1 | {'18231807': 2} | {'18231807': 11} | bad ordering (relevant paper retrieved but pushed below rank 10) | True | False |
| 1159 | 1 | {'12584053': 2} | {'12584053': 23} | bad ordering (relevant paper retrieved but pushed below rank 10) | True | True |
| 347 | 1 | {'11902109': 1} | {'11902109': 4} | partial (fewer relevant papers in top 10) | True | True |
| 200 | 1 | {'18231807': 1} | {'18231807': 4} | partial (fewer relevant papers in top 10) | True | False |
| 1307 | 1 | {'18231807': 3} | {'18231807': 15} | bad ordering (relevant paper retrieved but pushed below rank 10) | True | False |

Triage counts (mechanical, from ranks): 7 x bad ordering (relevant paper retrieved but pushed below rank 10); 3 x partial (fewer relevant papers in top 10). 10 of 10 have exactly one judged relevant paper, so one unjudged-but-relevant paper ahead of it counts as a full loss (sparse judgments). Observed: in none of the ten is the relevant paper missing from E's top 100; each was ranked lower by E than by BM25. Hypothesis, not tested here: RRF let semantically close but unjudged papers outrank a paper that BM25 matched on a rare term.

### One failure, reproduced: query 211
**Observed (saved runs):** the query is *COPI coatmer is involved in viral replication.* The one relevant paper, *COPI Complex Is a Regulator of Lipid Homeostasis* (id 13794374), is BM25 rank 1 and E rank 17, so it is inside E's top 100; nDCG@10 falls from 1.0 to 0. E's top result is a paper on SIV replication dynamics. **Hypothesis (not tested):** the dense side favours generic viral-replication papers over the rare token COPI. Behaviour is left unchanged and the query is not special-cased: changing fusion to rescue queries chosen from this table would tune on the validation set that selected the system. The observed ranks are pinned by `tests/test_decisions.py::test_failure_case_ranks_are_reproduced`. Observed downstream: because E rank 17 is inside the top-20 window that F and G rerank, F places the paper at rank 2 and G at rank 1 in the saved runs.

## Three largest wins: E versus A

| query | relevant ranks in A | relevant ranks in E |
|---|---|---|
| 687 | {'4452659': 29} | {'4452659': 2} |
| 342 | {'7873737': 25, '5884524': 3} | {'7873737': 4, '5884524': 1} |
| 680 | {'9315213': 4} | {'9315213': 1} |
