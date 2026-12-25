# Evidence Search

A reproducible search engine for scientific abstracts. Type a claim, get **ranked related papers to inspect**.
It retrieves related evidence only: it never judges whether a claim is true, and a retrieval score is not a confidence.

**Problem.** A researcher on one laptop has a claim and wants related papers within a 500 ms P95 budget. Is neural search worth its cost?

**Verified finding.** On the 121 held-out validation queries, BM25 (13 ms P95) is statistically indistinguishable from the best neural
pipeline, fine-tuned reranking G (nDCG@10 0.7090 vs 0.7084), which costs 2,389 ms P95. So BM25 is the default. Proof:
[serving_benchmark.md](docs/serving_benchmark.md) and [decision_check.md](docs/decision_check.md).

**Important limitation.** Everything is one seed, one small clustered validation split and one laptop with the load generator on the
same host. The F-to-G gain (+0.022) has a query interval that just touches zero and a group interval that includes it, so it is not
established. The official test set was inspected once and cannot be reused for tuning.

**Question:** when is neural retrieval or reranking worth the extra latency and compute versus BM25?

![Compare view: A BM25 vs E hybrid on real SciFact](docs/screenshot.png)
*Real capture (headless Edge, 2026-12-24) of the compare view served by the real pipeline: BM25 (A) on the left, the
fine-tuned hybrid (E) on the right, validation query. Rank-change chips, stage timings and the weights fingerprint are
shown per column.*

## Three kinds of numbers (kept apart on purpose)

BEIR SciFact, 5,183 abstracts, one CPU laptop (i5-11260H, 6 cores), single seed.

| system | **historical test nDCG@10** (300 q, scored once) | **validation nDCG@10** (121 q, used for selection) | **measured serving P95, c=1** (validation queries, HTTP) |
|---|---|---|---|
| A BM25 | 0.6708 | 0.7084 | 13 ms |
| E hybrid (BM25 + fine-tuned MiniLM) | 0.6988 (+0.028, 95% CI [+0.003, +0.051]) | 0.6553 | 38 ms |
| F E + pretrained cross-encoder, top 20 | 0.7005 | 0.6873 | 2,186 ms |
| G E + fine-tuned cross-encoder, top 20 | 0.7233 (+0.053, [+0.023, +0.082]) | 0.7090 | 2,389 ms |

* Test column: historical, from `runs/20261223-141650-final-eval-*`, untouched. Validation column: recomputed offline in the
  new serving benchmark and equal to the historical values to four decimals. Latency column: new, from
  [docs/serving_benchmark.md](docs/serving_benchmark.md) (separate server process per variant, 3 x 60 s runs; F and G have only
  about 100 successful requests per concurrency level, so their tails are weak estimates).
* **Frozen decision (validation + latency rule): BM25.** It is the historical auto choice and is unchanged. Re-applying the
  same rule to the new measurements also selects A (F and G exceed the 500 ms budget at 2.2 s and 2.4 s).
* On validation G ties BM25 (0.7090 vs 0.7084) and on test it was ahead, but at about 180x BM25's latency. Validation and test
  disagree on E; see [docs/analysis.md](docs/analysis.md). The test set has been inspected, so further tuning needs new data.
* No claim here concerns production traffic or users. Earlier wording about G and the latency budget is corrected in
  [docs/clarifications.md](docs/clarifications.md).

## Try it

Offline fixture demo (14 invented abstracts, BM25 only, no downloads; labelled as such in the UI):
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -c requirements/constraints-light.txt -e ".[dev]"
.\.venv\Scripts\python tasks.py smoke
.\.venv\Scripts\python tasks.py serve        # http://127.0.0.1:8000
```
```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -c requirements/constraints-light.txt -e ".[dev]" && python tasks.py smoke && python tasks.py serve
```
Real pipelines (A, B, D1, E, F, G) with the Compare view: `pip install -c requirements/constraints-ml.txt -e ".[dev,ml,onnx,bench]"`,
`python tasks.py fetch-models`, build or restore the artifacts (`python tasks.py doctor` lists what is missing and the command
that creates it), then `python tasks.py serve-scifact`. Docker: `docker build --target lite .` (offline demo) or `--target ml`
with models and indexes mounted read-only. Full instructions: [docs/setup.md](docs/setup.md), [docs/deploy.md](docs/deploy.md).

## Reviewer checklist (under five minutes, no models needed)
1. `python tasks.py smoke` prints `smoke: OK [offline fixture]` (14 invented abstracts, hand-derived expected rankings).
2. `python tasks.py serve`, open http://127.0.0.1:8000: the page says OFFLINE FIXTURE DEMO; Compare refuses identical pipelines.
3. `python -m evidence_search.selfcheck --spawn` passes 15 HTTP checks (UI, examples, report, health, metrics, search, a clean 503).
4. Read [serving_benchmark.md](docs/serving_benchmark.md): table, failure counts, selection rule; then
   [decision_check.md](docs/decision_check.md): paired intervals and the failure case.
5. With the real artifacts: `python tasks.py serve-scifact`, Compare A vs E on the first example (live inference, not a recording).
The screenshot above is a real capture of that last step. `tasks.py doctor` says what is missing when artifacts are absent.

## Failure case and recovery
*Failure:* validation query 211, "COPI coatmer is involved in viral replication." BM25 ranks the one relevant paper first (rare token
"COPI"); the trained hybrid ranks it 17th because the dense side prefers generic viral-replication papers (decision_check.md).
*Operational failure:* with `EVIDENCE_ENABLE_ADMIN=1` the drill injects 40 worker exceptions and an unavailable mode: explicit
requests get 503, `auto` falls back visibly, `es_inflight` returns to 0 and readiness stays 200.
*Bad model bundle:* a config whose weights pin or index does not match refuses to start (no traffic). Rolling back means starting with the
previous config; see [deploy.md](docs/deploy.md#rollback).

## Architecture

```mermaid
flowchart LR
  Q[query] --> A[BM25 top 100]
  Q --> D[dense exact search top 100]
  A --> R[RRF fusion]
  D --> R
  R -->|E| OUT[ranked results]
  R --> CE[cross-encoder, top 20]
  CE -->|F pretrained / G fine-tuned| OUT
  A -->|A| OUT
```
One FastAPI process loads each model once. Named variants (A, B, D1, E, F, G, plus `auto`) are served through one
allowlisted registry; `GET /v1/variants` shows what is loaded and the weights fingerprints; every response states the
requested and actual variant. At most `MAX_CONCURRENCY` searches run, `MAX_QUEUE` wait (429 beyond), `TIMEOUT_S` bounds wait plus
execution (504), explicit unavailable variants fail with 503, and only `auto` falls back, visibly. Exact search is used
for dense retrieval; the 100,000-document experiment in [docs/scale_experiment.md](docs/scale_experiment.md) shows when that
stops being enough.

## Evidence

| what | where |
|---|---|
| experiment design (frozen before training) | [docs/experiment_plan.md](docs/experiment_plan.md), [docs/data_card.md](docs/data_card.md) |
| historical results, training curves, failure drill | [docs/report.md](docs/report.md), [docs/analysis.md](docs/analysis.md) |
| new validation serving benchmark (A, E, F, G) | [docs/serving_benchmark.md](docs/serving_benchmark.md) |
| ONNX / INT8 for G | [docs/serving_benchmark.md](docs/serving_benchmark.md#onnx-and-int8-for-g) |
| FAISS 100k scalability | [docs/scale_experiment.md](docs/scale_experiment.md) |
| corrections to earlier wording | [docs/clarifications.md](docs/clarifications.md) |
| change-by-change paired comparisons, regression audit | [docs/decision_check.md](docs/decision_check.md) |
| engineering decision record | [docs/decision_record.md](docs/decision_record.md) |
| audit of this release | [docs/finish_audit.md](docs/finish_audit.md) |
| CI | [run 51300566034](https://github.com/yashsinghal2004/evidence-search/actions/runs/51300566034) passed for revision `ce5f58e` only; the workflow has changed since and has not run on newer commits |

## Limitations
Small, clustered validation split; one seed; laptop hardware with the load generator on the same host; the official test set was
inspected once; D1 epoch 3 never ran (interrupted); SciFact judgments are sparse, so unjudged relevant papers count as misses;
the screenshot and examples come from the validation split; no live deployment exists.
