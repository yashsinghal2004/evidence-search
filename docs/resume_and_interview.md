# Resume bullets, demo script, interview guide

## Resume bullets (every figure traces to a run artifact)
1. Built and evaluated a scientific-abstract search engine (BM25, MiniLM dense, RRF hybrid, cross-encoder rerank) on
   BEIR SciFact (5,183 abstracts; 300 held-out test queries; CPU only), with a frozen pre-registered selection rule and a
   one-time test evaluation: hybrid retrieval with a self-fine-tuned bi-encoder improved nDCG@10 from 0.671 to 0.699
   (+0.028 absolute, 95% bootstrap CI [+0.003, +0.051]); `runs/20261223-141650-final-eval-*`.
2. Fine-tuned a cross-encoder reranker on mined training negatives: nDCG@10 0.723 vs 0.671 for BM25 (+0.053 absolute,
   +7.8% relative, CI [+0.023, +0.082]) but ~2.0 s P95 per query on a 6-core laptop CPU (measured with the pretrained
   cross-encoder, same architecture) versus 16 ms for BM25, so it failed the 500 ms serving budget; documented the
   trade-off, an ONNX/INT8 experiment (4x smaller, no faster) and a reranker-failure/recovery drill.

Avoid: "production scale", "state of the art", "served users". Single seed; test set small; local laptop, not a server.

## 90-second demo script
1. (0:00) `python tasks.py serve`; open the page: "retrieval only, no truth judgments".
2. (0:15) Click the validation example "Lamins ... nuclear membrane"; press **Compare with BM25**.
3. (0:30) Point at BM25's top hit matching generic words, and the hybrid's rank-change arrows and highlighted keyword matches.
4. (0:50) Show stage timings (BM25 ~10 ms, +encode ~25 ms) and open the benchmark report link.
5. (1:05) Show the frozen decision: BM25 selected on validation+latency; test shows hybrid/rerank +0.03/+0.05.
6. (1:20) Name the limitation: validation and test disagreed; that is the interesting finding.

## Interview guide (answer from this repo)
1. **Why not trust the first validation result?** Validation (121 q, clustered) ranked BM25 first; test ranked learned systems higher. `docs/analysis.md`.
2. **Hard negatives?** `mine.py`: ranks 5-50 of RRF(BM25, dense), known positives/duplicates/near-copies removed; false-negative risk stays. D1 vs D0: +0.009 val.
3. **Leakage?** Grouped split (`split.py`), audit, test qrels read only in `final_eval.py` (test enforces it), one-time lock file.
4. **In-batch negatives?** `train.py contrastive_loss` + `allowed_mask`; unit tests in `tests/test_phase4.py`.
5. **Truncation?** 71.6% of abstracts exceed 256 tokens; dense nDCG 0.590 vs 0.572 truncated/not: no evidence it explains misses.
6. **RRF?** `fusion.py`: ranks only, k=60, missing list contributes 0; raw BM25 and cosine are incomparable.
7. **Candidate recall?** Rerank@50 on E: 0.953 recall; reranker cannot recover docs outside the list.
8. **nDCG vs MRR?** nDCG uses graded, multi-position gain; MRR only first hit. Both in `metrics.py`.
9. **Quantization trade-off?** INT8: 90.9 -> 23.0 MB, nDCG +0.0006, top-10 overlap 0.966, but not faster here and used more RAM; cause undiagnosed.
10. **Overload?** `api.py`: bounded concurrency/queue (429), timeout (504, slot freed on thread end), fallback accounting; tests in `test_phase6.py`.
11. **At a million documents?** Exact 384-d float32 scan ~1.5 GB and ~linear time; you would move to ANN (HNSW) and measure recall loss (optional Phase 9, NOT run).

**Experiment to rerun yourself:** re-split validation with 3 seeds (or 5-fold on train) and recompute BM25-vs-E-vs-G.
If E and G beat BM25 in most folds, the 121-query validation was misleading; if not, the test gain is a property of the
test queries. Either outcome tells you how much to trust a single small validation set.

---
**Dated clarification (2026-12-25).** Bullet 2's "failed the 500 ms serving budget" and "~2.0 s P95 ... measured with the pretrained
cross-encoder" are superseded by a direct measurement of the fine-tuned reranker G: 2,389 ms P95 at concurrency 1
([serving_benchmark.md](serving_benchmark.md)). Its validation gain over BM25 is +0.0006 nDCG@10 and F-to-G is not
established by paired intervals ([decision_check.md](decision_check.md)). The test figures above are historical and unchanged.
This file is interview preparation, not part of the product documentation.
