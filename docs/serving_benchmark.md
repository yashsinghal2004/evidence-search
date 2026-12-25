# Serving benchmark on validation queries (A, E, F, G)

_Run `20261224-124343-serving-benchmark-219a80c173bc`. Validation split only (121 held-out training queries); the official test set was not read. Mode: **full**. This report is separate from the historical frozen decision and does not change it._

## Conditions
- Host: Intel64 Family 6 Model 141 Stepping 1, GenuineIntel, 6 cores / 12 threads, 15.7 GB RAM, Windows-11-10.0.26300-SP0
- Power at start: {'on_battery': False, 'percent': 61}; Power Scheme GUID: 381b4222-f694-41f0-9685-ff5bb260df2e  (Balanced)
- Server: uvicorn, 1 process per variant, MAX_CONCURRENCY=2, MAX_QUEUE=16, TIMEOUT_S=30; one fresh process per variant; load generator on the same host; no result cache; top_k=10
- Per variant: cold start, first request, 30 warm-up requests, concurrency [1, 4], 3 run(s) x 60 s; throughput uses elapsed time including drain
- Packages: torch 2.16.0, transformers 5.27.1, sentence-transformers 6.3.0, python 3.12.10; git ce5f58e483 (dirty: True)
- A response counts as a success only if status is 200, the server reports the requested variant and the expected checkpoint fingerprint, no fallback occurred, and the returned ids equal the offline ranking of that variant.

## Quality (offline, validation, same code path as serving) and latency
| variant | val nDCG@10 (fresh) | historical val nDCG@10 | P50 ms c=1 | P95 ms c=1 | P99 ms c=1 | ok req/s c=1 | P95 ms c=4 | ok req/s c=4 | n ok c=1 | cold start s | sampled peak RSS MB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 0.7084 | 0.7084 | 7 | 13 | 18 | 133.18 | 42 | 167.19 | 24174 | 6.6 | 312 |
| E | 0.6553 | 0.6553 | 27 | 38 | 47 | 35.46 | 109 | 46.12 | 6739 | 16.9 | 580 |
| F | 0.6873 | 0.6873 | 1850 | 2186 | 2541 | 0.55 | 6573 | 0.71 | 98 (small sample) | 13.1 | 905 |
| G | 0.7090 | 0.7090 | 1857 | 2389 | 2417 | 0.53 | 6226 | 0.73 | 96 (small sample) | 13.1 | 891 |

Latency columns are the median over the repeated runs of each run's percentile; 'small sample' flags runs with fewer than 100 successful requests, where P95/P99 are weak estimates.

## Failures and wrong-model responses
| variant | requests | non-200 | fallbacks | wrong variant/fingerprint | id mismatch vs offline |
|---|---|---|---|---|---|
| A | 53793 | 0 | 0 | 0 | 0 |
| E | 15136 | 0 | 0 | 0 | 0 |
| F | 235 | 0 | 0 | 0 | 0 |
| G | 237 | 0 | 0 | 0 | 0 |

## Selection rule applied to these numbers (validation only)
Rule (from docs/experiment_plan.md): P95 < 500 ms at concurrency 1 and < 1% failures or fallbacks; then the fastest variant within 0.01 absolute nDCG@10 of the best eligible one.

- **A**: nDCG@10 0.7084, P95(c=1) 13 ms, eligible
- **E**: nDCG@10 0.6553, P95(c=1) 38 ms, eligible
- **F**: nDCG@10 0.6873, P95(c=1) 2186 ms, EXCLUDED: P95 2186 ms >= 500 ms budget at c=1
- **G**: nDCG@10 0.7090, P95(c=1) 2389 ms, EXCLUDED: P95 2389 ms >= 500 ms budget at c=1

**Result of the rule on this run: A**

Not measured here (kept separate): B (pretrained dense) and D1 (fine-tuned dense) were not benchmarked over HTTP in this run. The historical frozen decision (BM25) and the historical test report are unchanged.

## ONNX and INT8 for G
Run `runs/20261224-131356-onnx-compare-G-70886eef10ef` (121 validation queries x 20 candidates from E, 6 threads, identical pairs; each backend
in its own process; the machine was not otherwise idle for the whole run, so latencies are indicative). Pretrained-model numbers from the
original benchmark are not attributed to G.

| backend | file size | P50 ms | P95 ms | peak RSS MB | max abs logit diff vs torch | top-10 overlap | val nDCG@10 |
|---|---|---|---|---|---|---|---|
| PyTorch FP32 | 90.9 MB | 1798 | 2729 | 663 | 0 | 1.000 | 0.7090 |
| ONNX FP32 | 91.0 MB | 4217 | 7618 | 1717 | 6.2e-6 | 1.000 | 0.7090 |
| ONNX INT8 (dynamic) | 23.0 MB | 4071 | 6596 | 2176 | 0.92 | 0.969 | 0.7104 (+0.0015) |

* ONNX FP32 reproduces PyTorch to 6e-6, so the export is correct. INT8 is 3.9x smaller, changes logits by up to 0.92, keeps 96.9% of the
  top-10 and moves nDCG@10 by +0.0015 (noise-level on 121 queries; not an improvement claim).
* **Regression:** both ONNX backends were 2.3x slower than PyTorch and used 2.6-3.3x more memory, as on the pretrained model. The cause was
  not diagnosed. Neither is wired into serving; PyTorch FP32 remains the measured path.
