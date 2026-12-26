# Design notes (maintained engineering explanations)

Short answers to "why is it built this way", each pointing at code and evidence. Numbers are quoted from saved runs; the run is named.

- **Grouped split and leakage.** `split.py` links training queries that share normalised text or a positive paper (union-find) and keeps
  whole groups on one side, so no relevant paper is shared across the train/validation boundary. Test labels are read only in
  `final_eval.py`, behind an explicit environment opt-in, the frozen manifest and a one-time lock file. Within validation the same
  linkage is used to resample connected groups (`decisions.positive_groups`): 121 queries fall into 68 groups.
- **Hard negatives.** `mine.py` takes ranks 5-50 of RRF(BM25, original pretrained dense) for each training query and removes known positives, duplicates and
  near-copies. A mined negative can still be an unjudged relevant paper (false-negative risk). The matched D0 to D1 comparison
  (`runs/20261224-160344-decision-check-4e44b146f98a`): +0.0091 nDCG@10 on validation, both intervals spanning zero.
- **In-batch negatives.** `train.py contrastive_loss` masks other positives of the same query with `allowed_mask`
  (`tests/test_phase4.py`).
- **Reciprocal rank fusion.** `fusion.py` uses ranks only (k=60; a missing list contributes 0), because raw BM25 scores and cosine
  similarities are not comparable.
- **Truncation.** 71.6% of abstracts exceed the 256-token encoder limit (`truncated_fraction` in the D0/D1 epoch metrics). No saved
  analysis shows truncation explains the misses.
- **Candidate depth.** F and G score only E's top 20, so a relevant paper outside that window cannot be recovered by the reranker.
- **Overload.** `admission.py` and `api.py`: bounded concurrency and queue (429), one deadline for wait plus execution (504), explicit
  unavailable variants answer 503, only `auto` falls back and says so. Regression tests: `tests/test_api_reliability.py`.
- **Metrics.** nDCG@10 uses graded gains over the top 10; MRR@10 only the first hit (`metrics.py`).
- **Scale.** Dense search is exact. The 100,000-question Quora study (`docs/scale_experiment.md`) measures index-only search for FAISS
  Flat and HNSW; it does not measure SciFact API latency or relevance.
- **ONNX / INT8.** The saved comparisons are in `docs/serving_benchmark.md` (G) and the historical report (pretrained model); neither is
  faster than PyTorch here and the cause is undiagnosed.
