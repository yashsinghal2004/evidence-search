# Error analysis and interpretation

All failure cases below come from the **validation** split (121 queries), inspected via saved rankings
(`runs/*eval-dev*`, `runs/*rerank-dev*`). Counts of validation queries with nDCG@10 = 0:
BM25 17, pretrained dense 36, E+rerank@20 20. "Unlabeled" means not confirmed wrong: SciFact judgments are sparse.

| # | query (validation id) | what happened | category |
|---|---|---|---|
| 1 | Q351 "Distant CREs are important for transcriptional regulation." | positive "Enhancer Evolution across 20 Mammalian Species": missed by BM25, dense, hybrid and reranker (not in top 100) | vocabulary mismatch / abbreviation (CRE vs enhancer) |
| 2 | Q704 "Long-range chromatin interactions regulate transcription." | same positive, missed by every system | vocabulary mismatch |
| 3 | Q224 "Cancer-associated fibroblasts (CAFs) are constituents of tumor microenvironments" | positive is a general microenvironment review (BM25 rank 91, dense 22); BM25 top-1 is a CAF-specific paper that is probably relevant but unjudged | unlabeled, not confirmed wrong; generic claim |
| 4 | Q225/Q226 (CAF "no known interaction" vs "interact") | opposite claims, identical retrieval problem and same positive | negation: retrieval is polarity-blind by design |
| 5 | Q484/Q486 (H4 G94P "induce" vs "inhibit" chromatin assembly) | identical ranks (13) for both polarities | negation / antonym |
| 6 | Q688 "Lamins have no effect on nuclear membrane structure maintenance." | positive "Autophagy mediates degradation of nuclear lamina": BM25 rank 18, dense 3 | negation + paraphrase |
| 7 | Q686/Q687 (lamins "inner layer of the mitochondrial/nuclear membrane") | BM25 29 or miss; dense/hybrid/rerank 2-5. Positive says "nuclear lamina", query says "nuclear membrane" | paraphrase: learned methods win |
| 8 | Q414 "Female carriers of APOE4 have increased risk for Alzheimer's" | positive (366 words) ranks 16/17/15/7 across systems | long abstract, possible truncation (cause NOT verified; overall truncation check found no dense penalty) |
| 9 | Q679 "LSD1-positive promoters are associated with RNA polymerase II" | positive at ranks 13-20 everywhere | ambiguous terms (many histone/promoter papers) |
| 10 | Q69 "Activation of PPM1D enhances p53 function." | BM25 rank 1 (exact gene name), dense 12, **reranker 18** | incorrect reranking: exact rare term lost |
| 11 | Q1258 "Wdr5 recruitment depends on Kat8." | BM25 1; hybrid 13; reranker 7. Positive uses alias MOF for Kat8 | alias; BM25 found it through Wdr5 |
| 12 | Q680/Q682 (FGF21 lifespan claims) | positive about atherosclerosis; BM25 rank 3-4, hybrid/reranker rank 1 | learned method wins; BM25 top hit unrelated ("Rembrandt Scholz") |

**Where BM25 wins:** rare exact identifiers (PPM1D, Wdr5). **Where learned methods win:** paraphrase where the
query's generic words ("membrane", "layer", "all") pull in unrelated papers (Q680-Q687). The UI screenshot
(`docs/screenshot.png`) shows exactly this: BM25 puts "Parallel processing in the mammalian retina" first
because it matches generic words, while the hybrid ranks lamin/nuclear-lamina papers higher.

## Why validation and test disagree

| | validation (121 q) | test (300 q) |
|---|---|---|
| BM25 nDCG@10 | 0.7084 | 0.6708 |
| E hybrid | 0.6553 (-0.053) | 0.6988 (+0.028, CI [+0.003, +0.051]) |
| G reranker | 0.7090 (+0.001) | 0.7233 (+0.053, CI [+0.023, +0.082]) |
| C hybrid (pretrained) | 0.6473 (-0.061) | 0.6893 (+0.019, CI [-0.006, +0.042]) |

Validation said "BM25 is clearly best"; test says the learned systems are modestly better. Likely contributors
(none individually tested): (1) 121 queries is small and queries come in clusters of near-identical claims (e.g. the
lamin and CAF families), so one cluster moves the mean by points; (2) the validation split was grouped by shared
positive papers, which may make it systematically harder for dense models than the test distribution; (3) the 0.01
tolerance rule is sensitive to noise of this size. The frozen rule picked BM25 on the validation evidence plus latency,
and that decision was **not changed after seeing test results** (that would be test-based selection). The honest
reading: with this data, hybrid/rerank gains over BM25 are real but small (+0.03 to +0.05 nDCG@10), the best one
(G) is >100x slower than BM25 on CPU, and a larger validation set or cross-validation on train+validation would be
needed to choose between them confidently. The test set has now been inspected: any further tuning must be
validated on new data.
