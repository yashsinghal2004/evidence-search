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
| variant | val nDCG@10 (fresh) | historical val nDCG@10 | P50 ms c=1 | P95 ms c=1 | P99 ms c=1 | ok req/s c=1 | P95 ms c=4 | ok req/s c=4 | n ok c=1 | cold start s | sampled peak RSS MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 0.7084 | 0.7084 | 7 | 13 | 18 | 133.18 | 42 | 167.19 | 24174 | 6.6 | 312 |
| E | 0.6553 | 0.6553 | 27 | 38 | 47 | 35.46 | 109 | 46.12 | 6739 | 16.9 | 580 |
| F | 0.6873 | 0.6873 | 1850 | 2186 | 2541 | 0.55 | 6573 | 0.71 | 98 (small sample) | 13.1 | 905 |
| G | 0.7090 | 0.7090 | 1857 | 2389 | 2417 | 0.53 | 6226 | 0.73 | 96 (small sample) | 13.1 | 891 |

Latency columns are the median over the repeated runs of each run's percentile; 'small sample' flags runs with fewer than 100 successful requests, where P95/P99 are weak estimates.

### How to read the latency numbers
- **Aggregation:** each 60 s run yields its own P50/P95/P99 over that run's successful requests; the table shows the median of the per-run values across the repeats (the per-run values are listed below). A P95 is not pooled across runs.
- **Concurrency:** closed-loop clients, one request in flight per client. At c=1 the server is never queued; at c=4 the server admits at most the configured concurrency (uvicorn, 1 process per variant, MAX_CONCURRENCY=2, MAX_QUEUE=16, TIMEOUT_S=30), so c=4 latencies include queue wait.
- **Sample counts:** A and E have thousands of successful requests per level. F and G are about 0.5 requests per second, so each 60 s run has roughly 30-50 successes: their P95 rests on the slowest one or two requests per run and the P99 on essentially the maximum. Treat F and G tails as indicative, not precise.
- **Same host:** the load generator ran on the machine under test, which inflates tails slightly. This is one laptop; nothing here describes other hardware or production traffic.
- **Do not compare across experiments:** these latencies are over HTTP on validation queries. The FAISS study measures index-only search on a different corpus and encoder; neither implies a speedup of the other.

| variant | c | per-run P95 ms | per-run successful requests |
|---|---|---|---|
| A | 1 | 12, 14, 13 | 7992, 7752, 8430 |
| A | 4 | 42, 38, 45 | 9450, 10132, 10037 |
| E | 1 | 30, 39, 38 | 2602, 2009, 2128 |
| E | 4 | 109, 130, 104 | 2770, 2610, 3017 |
| F | 1 | 1943, 2186, 2393 | 34, 34, 30 |
| F | 4 | 6644, 6229, 6573 | 46, 46, 45 |
| G | 1 | 2389, 2408, 2257 | 32, 31, 33 |
| G | 4 | 6226, 6225, 6327 | 48, 47, 46 |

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

| backend | file size | P50 ms | P95 ms | peak RSS MiB | max abs logit diff vs torch | top-10 overlap | val nDCG@10 |
|---|---|---|---|---|---|---|---|
| PyTorch FP32 | 90.9 MB | 1798 | 2729 | 663 | 0 | 1.000 | 0.7090 |
| ONNX FP32 | 91.0 MB | 4217 | 7618 | 1717 | 6.2e-6 | 1.000 | 0.7090 |
| ONNX INT8 (dynamic) | 23.0 MB | 4071 | 6596 | 2176 | 0.92 | 0.969 | 0.7104 (+0.0015) |

* ONNX FP32 reproduces PyTorch to 6e-6, so the export is correct. INT8 is 3.9x smaller, changes logits by up to 0.92, keeps 96.9% of the
  top-10 and moves nDCG@10 by +0.0015 (noise-level on 121 queries; not an improvement claim).
* **Regression:** both ONNX backends were 2.3x slower than PyTorch and used 2.6-3.3x more memory, as on the pretrained model. The cause was
  not diagnosed. Neither is wired into serving; PyTorch FP32 remains the measured path.
