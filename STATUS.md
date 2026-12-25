# STATUS

_Last updated: 2026-12-21_

## Environment (measured)
Windows 11 Home, Python 3.12.x (venv `.venv`; 3.11 not installed, 3.10 also present), Intel i5-11260H
(6 cores / 12 threads), 15.7 GB RAM (~3.4 GB free at start), NVIDIA GTX 1650 Max-Q 4 GB VRAM,
158 GB free disk, network OK, Docker 29.1.2 present, **no `make`, no `uv`** -> `tasks.py` is the
cross-platform runner and `Makefile` is a thin wrapper.

## Phase 1 â€” vertical slice: DONE (verified)
Commands run and results:
- `python tasks.py smoke` -> 6/6 queries match hand-derived rankings, `smoke: OK [offline fixture]`
- `python tasks.py test` -> 32 passed
- `python tasks.py lint` -> ruff check and format check clean
- `python tasks.py search` -> real CLI search, `dietary fiber intake` -> d09, d08, d03

Artifacts: `fixtures/tiny/{corpus.jsonl,queries.jsonl,qrels.tsv,expected.json}`, `src/evidence_search/`.

Decision: BM25 expected rankings were derived by hand from tf/length/idf reasoning *before*
running the code (q2: d04 beats d02 because "rest" appears twice in d04). They matched.
Limitation: the fixture is 14 invented documents; it proves plumbing and edge cases, not quality.
Unrelated warning: Starlette deprecates `TestClient`-with-`httpx`; harmless.

## Phase 3 — baselines + hybrid: DONE (verified on validation)
- `python tasks.py index` -> 5183 docs, dim 384, model rev `1110a243fd...`, 156 s on CPU;
  **71.6% of abstracts exceed the 256-token limit and are truncated** (recorded in the index manifest).
- `python tasks.py eval-dev` -> run `runs/20261221-225220-eval-dev-3c1fff21542c` (121 VALIDATION queries,
  first-stage depth 100, warm, CPU, one process):

| system | nDCG@10 | Recall@10 | MRR@10 | Recall@100 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|
| A BM25 | **0.7084** | 0.8325 | 0.6795 | 0.9322 | 2.2 | 4.1 |
| B dense (pretrained MiniLM) | 0.5837 | 0.6882 | 0.5565 | 0.8678 | 10.1 | 15.7 |
| C hybrid RRF | 0.6473 | 0.7667 | 0.6219 | **0.9752** | 11.7 | 16.0 |

- Reading: pretrained dense is 0.125 nDCG@10 *worse* than BM25 here, and RRF with it is also worse
  than BM25 alone, but hybrid gives the best candidate recall (0.975 vs 0.932), which matters for
  reranking. These are single-run validation numbers; no variance estimate, no significance test.
- Truncation check (`analysis.json`): dense nDCG is 0.590 when a positive is truncated vs 0.572 when
  not, so truncation does **not** explain dense misses; preprocessing left unchanged.
- Tests: 52 pass (RRF math, missing candidates, stable ties, cosine equivalence, reload, stale-index
  rejection, plus a real-model test that CLI and API return identical IDs for bm25/dense/hybrid).
- Env notes: HF downloads stalled via `huggingface_hub` (network ~50 KB/s); model files are fetched with
  curl pinned to commit 1110a243 into `models/all-MiniLM-L6-v2` (git-ignored). Run with `HF_HUB_OFFLINE=1`.
Decision: fuse by rank (RRF) not scores, since BM25 and cosine scores are incomparable.
Limitation: BM25 may be favoured by SciFact's claim-style queries copying abstract vocabulary, and
sparse judgments undercount dense hits on unjudged-but-relevant papers.

## Phase 4 - train the retriever: DONE with caveats (validation only)
- `python -m evidence_search.mine`: 783 (query, positive, hard-negative) triples from the 688 TRAIN queries only;
  negatives from RRF(BM25, base dense) ranks 5-50; 244 known positives removed from candidate pools; 130
  already-used removed; 0 random fallbacks. False-negative risk (unjudged-but-relevant) is NOT removed.
- Tiny real-model sanity (`train smoke`): finite losses, 101 tensors changed, reloaded checkpoint == live model,
  rebuilt index retrieves its own doc.
- Custom PyTorch loop, masked MNRL (known positives/duplicates never act as in-batch negatives; unit-tested),
  seed 42, lr 2e-5, batch 16, warmup 0.1, clip 1, fp32 CPU.

| system (validation) | nDCG@10 | Recall@100 |
|---|---|---|
| B pretrained dense | 0.5837 | 0.8678 |
| D0 epoch 1 / 2 / 3 | 0.5771 / 0.5734 / 0.5678 | 0.868 / 0.868 / 0.860 |
| D1 epoch 1 / 2 | **0.5862** / 0.5705 | 0.863 / 0.851 |
| C hybrid (A+B) | 0.6473 | 0.9752 |
| E hybrid (A + D1 epoch 1) | 0.6553 | 0.9736 |

- Reading: fine-tuning did NOT help meaningfully. D0 is worse than the pretrained model at every epoch; D1
  epoch 1 is +0.0025 over B (inside plausible noise, single seed). Hard negatives helped relative to D0 (+0.009).
  E is +0.008 over C. Quality falling after epoch 1 suggests overfitting 783 pairs.
- CAVEATS: D1 was killed at step 98/147 (session ended) so **epoch 3 was never run/evaluated**; no extra seeds
  were run (no variability estimate); D1 epoch 1 selected among evaluated epochs by validation nDCG@10.

## Phase 5 - reranking and optimisation: DONE (validation only)
- F = `cross-encoder/ms-marco-MiniLM-L6-v2` (rev 233902d2), raw logit sort, max_len 512, batch 16, frozen first stage E.
  Runs `20261223-101300-rerank-dev-*` (E) and `20261223-102558-rerank-dev-*` (BM25 first stage, an EXTRA variant).

| first stage | depth | nDCG@10 | candidate recall@depth | CE latency p50 (single query) |
|---|---|---|---|---|
| E | none | 0.6553 | - | - |
| E | 10 / 20 / 50 | 0.6750 / 0.6873 / 0.6941 | 0.783 / 0.878 / 0.953 | 840 / 1678 / 4174 ms |
| BM25 | none | 0.7084 | - | - |
| BM25 | 10 / 20 | 0.7033 / 0.7033 | 0.833 / 0.891 | 821 / 1654 ms |

- G (fine-tuned reranker, 1 positive + 3 train negatives per query, 344 steps, lr 1e-5, BCE on single logit,
  batch 8): nDCG@10 **0.7090** @20 on E candidates (run `...train-reranker-G-de7e08b02e19`, ~48 min wall).
  A first G attempt (batch 16, all positives) was killed for RAM thrashing: `ABORTED.txt` in its run dir.
- ONNX (`benchmark-inference-5ac290ec917c`, 121 q x 20 pairs, 6 threads): ONNX FP32 matches torch (max |diff| 7.6e-6);
  INT8: 4x smaller (23 MB), nDCG +0.0006, top-10 overlap 0.966, max |logit diff| 1.06. BUT neither ONNX variant
  was faster than torch FP32 here (p50 1.69 s torch / 2.15 s INT8 / 2.76 s ONNX FP32) and both used more RAM
  (0.68 GB torch / 1.96 / 2.29 GB). Cause not diagnosed. GPU FP16 vs FP32: NOT MEASURED (CPU torch build).
- Conclusion on validation: no neural system beat plain BM25 on quality (0.7084); the best reranker equals it at
  ~1.7 s extra latency per query. Defensible negative result so far.

## Phase 6 - product: DONE (verified locally)
- FastAPI app (`/v1/search`, `/health/live|ready`, `/metrics`, `/v1/feedback`, `/report`, `/`), bounded concurrency + queue (429),
  timeout (504, slot freed when the worker ends), visible auto fallback, 503 for an unavailable explicit mode, stale index refuses
  to start, opt-in minimal feedback, bounded metric labels, one-page UI (textContent only, whole-word keyword highlight).
- Real screenshot: `docs/screenshot.png` (headless Edge, SciFact build, compare view). It exposed a substring-highlight bug, fixed.
  A hostile `<img onerror>` query produced no injected element (limited probe) plus a test scanning for innerHTML.
- NOT done: Prometheus scrape against a real server (config + queries in `ops/`, unverified), usability pilot.

## Phase 7 - DONE (plugged-in AC power for load test, drill, final eval)
- Load test `runs/20261223-135341-loadtest-run-*` (validation queries, top_k=10, 3x60 s per cell, loadgen on same host, warmup 30,
  cold start measured): BM25 p95 16 ms (c=1) / 39 ms (c=4), 112 / 179 rps, 153 MB; hybrid E p95 31 / 140 ms, 43 rps, 665 MB;
  rerank@20 p95 2.0 s / 6.6 s, 0.5-0.75 rps, 889 MB (only ~33-48 requests per run: flagged small sample). 0 failures.
- Failure drill `runs/*loadtest-drill-*`: reranker down -> 327/327 auto requests degraded to hybrid with a visible reason, counted as
  fallbacks (not reranker successes); explicit rerank -> 503; after restore 12/12 served by the reranker.
- Not measured: the "optimized" (ONNX INT8) variant under HTTP load (it was slower than torch offline, so not wired into serving);
  monetary cost per 1,000 requests (no defensible hourly price); concurrency 16.
- `freeze`: rule applied to validation + load-test data -> **BM25 selected** (reranker ineligible: P95 2.0 s > 500 ms). Read-only
  `artifacts/serving/selection_manifest.json`. Final variants (frozen before test labels): A, B, C, D0, D1, E, F@20 on E, F@20 on BM25, G.
- `eval-final` ran ONCE (`runs/20261223-141650-final-eval-*`; lock file written). TEST nDCG@10 (300 q), diff vs BM25 [95% bootstrap CI]:
  BM25 0.6708; B 0.6484 (-0.022 [-0.063,+0.017]); C 0.6893 (+0.019 [-0.006,+0.042]); D0 0.6673 (-0.004); D1 0.6821 (+0.011 [-0.028,+0.049]);
  E 0.6988 (+0.028 [+0.003,+0.051]); F@20 on E 0.7005 (+0.030 [-0.001,+0.061]); F@20 on BM25 0.6786 (+0.008 [-0.021,+0.036]);
  G 0.7233 (+0.053 [+0.023,+0.082]).
- **Validation and test disagree** (validation: BM25 best). The frozen decision was NOT changed after seeing test results. See
  `docs/analysis.md`. The test set is now inspected: further tuning needs new data.
- `docs/report.md` generated from artifacts by `tasks.py report`; earlier latency tables (eval-dev, rerank-dev, benchmark-inference) were run
  on battery with throttled CPU and are marked indicative.

## Phase 8 - PARTIAL
- Done: README (screenshot, result, limitation, quick start, diagram), `docs/analysis.md` (12 inspected validation cases, categories),
  `docs/resume_and_interview.md` (2 bullets from verified figures, 90 s demo script, 11 interview Qs), `docs/deploy.md`, Dockerfile,
  `.github/workflows/ci.yml`, `ops/prometheus.yml`.
- Verified: clean-directory reproduction (fresh venv, `.[dev]` only): smoke OK, 47 passed / 5 skipped (ML extras absent); full env 68 passed;
  ruff clean. This found and fixed a packaging bug (missing `psutil` dependency, tests importing torch unconditionally).
- NOT verified: Docker image build (daemon was off), CI run on GitHub, Prometheus scrape, any live deployment (none exists).

## Not done
Optional Phase 9 (exact vs HNSW at 100k docs), extra seeds, D1 epoch 3, GPU FP16 comparison, usability pilot.

## Next command
`python tasks.py report` after any new run; to continue science: cross-validate BM25 vs E vs G on train+validation folds (see LEARNING.md).


## 2026-12-24 addendum (finish pass; historical text above is unchanged)
Concurrency/permit bug fixed, named variants A-G served and benchmarked, wheel/Docker/CI repaired, scale experiment run. See
`docs/finish_audit.md` for evidence and `docs/clarifications.md` for corrected wording (notably: G's latency was unmeasured above; it is
now 2,389 ms P95 at c=1 in `docs/serving_benchmark.md`). The Phase 9 "not run" statements above are superseded by `docs/scale_experiment.md`.
