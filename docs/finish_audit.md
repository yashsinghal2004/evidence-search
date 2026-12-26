# Finish audit (2026-12-24)

Scope: the initial published revision (`ce5f58e`, a pre-rewrite commit ID) plus the uncommitted work of this pass. Everything below was run on one Windows 11 laptop
(i5-11260H, 15.7 GB), CPU only, offline for model work. Nothing was committed, pushed or deployed.

## Defects confirmed and fixed (each has a regression test)
| defect | evidence | fix | test |
|---|---|---|---|
| Permit released twice on worker error: `es_inflight` reached -4 after 4 failures (reproduced on the old code) | reproduction before the fix | `Admission`: handler owns the permit until submit, worker releases once, FIFO hand-off, no clamping | `tests/test_api_reliability.py` |
| Readiness required BM25: a server loading only E/F/G never became ready (found by the real wiring run) | wiring log | ready if any configured variant can serve | `test_ready_when_only_a_non_bm25_variant_is_loaded` |
| `train-reranker` needed an undocumented `--first-stage`; candidates unvalidated | task review | manifest-resolved, validated before any model loads; `--preflight` | `tests/test_repro*.py` |
| UI compare sent BM25 vs `auto` (identical pipelines) | code review | named variants, identical pairs disabled | `tests/test_e2e_http.py`, screenshots |
| Wheel lacked UI and fixtures; Docker reported `fixture_demo=false` on the fixture | wheel/Docker inspection | package-data, `PROFILE.json` | selfcheck 15/15 from an empty directory, in the wheel and in the container |
| Hardcoded `epoch1`, Windows paths in `loadtest`, `freeze`, `final_eval`, `rerank` | grep | manifest-driven `resolve.py` | `tests/test_repro.py` |
| Retraining or re-indexing could overwrite checkpoints/indexes | code review | `artifact_clashes`, `build_index(overwrite=False)`, unique run directories | `test_repro*.py` |
| Report always said "D1 stopped at step 98" | code review | status read from run artifacts | `test_training_completion_is_read_from_artifacts` |

## Verified results
* Tests (dev `.venv`, models present): see `progress/final_pytest.log` and the final report. Lint clean.
* Clean light venv from `constraints-light.txt`: 89 passed, 15 skipped (skips are real-model tests, each with a BLOCKED reason).
* Clean ML venv from `constraints-ml.txt`: 122 passed (before the last additions).
* Wheel installed from an empty directory: selfcheck 15/15. Docker lite: selfcheck 15/15, non-root, report served.
* Docker ml (505 MB), models and artifacts mounted read-only (write fails), variants A,E,G: `/v1/search` with variant G returned
  `actual_variant=G`, the reranker fingerprint `4069feea9b93`, rerank stage 2,173 ms.
* G is the served model: its top-10 equals the historical G run's top-10 on 121/121 validation queries; its weights fingerprint is
  pinned in `configs/variants.scifact.json`; F and G weights differ.
* Serving benchmark: [serving_benchmark.md](serving_benchmark.md) (G P95 2,389 ms at c=1, 6,226 ms at c=4; 0 failures, 0 fallbacks, 0 wrong
  fingerprints, 0 id mismatches in 237 G requests). Failure drill: 40 injected worker errors and an unavailable mode left
  `es_inflight=0`, `/health/ready` 200, F recovered with ids equal to offline; explicit F returned 503, `auto` fell back to E visibly.
* Prometheus (Docker) scraped a live server: target up, counters queryable.
* ONNX for G and 100k FAISS: [serving_benchmark.md](serving_benchmark.md#onnx-and-int8-for-g), [scale_experiment.md](scale_experiment.md).
* Integrity: all 96 baseline files under `runs/`, `artifacts/serving/`, `artifacts/final_eval.lock`, `artifacts/data/` have identical
  sha256 after the pass; 78 new files were added (new run directories). The test set was not re-evaluated; the historical test means
  recompute exactly from the saved per-query scores.

## Not verified / limits
GitHub Actions has not run on this work. The load generator shared the host. F/G tail latencies rest on about 100 successful requests per level.
ONNX is slower than PyTorch here and was not diagnosed. Quora scale results do not transfer to scientific abstracts.
