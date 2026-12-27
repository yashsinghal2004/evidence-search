# Evidence Search

[![ci](https://github.com/yashsinghal2004/evidence-search/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/yashsinghal2004/evidence-search/actions/workflows/ci.yml)

A search engine for scientific abstracts: type a claim, get **ranked related papers to inspect**. Search is retrieval only. It does
not verify claims, judge whether they are true, or return a confidence. An optional [answer view](#cited-answers-optional) adds a short
answer whose every statement links to the exact abstract passage it came from, and says so when there is not enough evidence; it
reports what abstracts state and still does not establish truth.

**Use case.** A researcher on one CPU laptop wants related papers for a claim within a 500 ms P95 budget. Is neural search worth its cost?

**Measured decision.** BM25 stays the default. On 121 validation queries the best neural pipeline (G, a fine-tuned reranker) scored
nDCG@10 0.7090 against BM25's 0.7084, a difference with no reliable support, at 2,389 ms P95 versus 13 ms
([serving benchmark](docs/serving_benchmark.md), [paired comparisons](docs/decision_check.md)).

**Answer demo.** `python -m evidence_search.demo` runs the cited-answer view offline (extractive; no model, no network). A real capture
over the SciFact abstracts ([captured/scifact_answers.txt](docs/captured/scifact_answers.txt)) shows the strength and the weakness: each
answer is a verbatim sentence whose citation matches the stored abstract exactly, but it can be a background sentence rather than an
answer. A local LLM (Qwen2.5 3B) was measured against it on the development set and did **not** beat it: [results](docs/local_llm_experiment.md).

| Evidence level | State |
|---|---|
| Retrieval (121 validation queries) | measured: BM25 default, neural not justified |
| Extractive answers, author-written development set | measured, 19/19 answerable of 29 invented-abstract cases; not held-out |
| Local LLM (Qwen2.5 3B via Ollama) | **measured on the development set only**: 14/19 correct vs 19/19 extractive, 0/81 outages after fixes, 0 false answers, p50 about 1.1 s; fails the release comparator, so generation stays opt-in |
| Independent human review | **pending**: tooling and protocol ready ([review_protocol.md](docs/review_protocol.md)), no reviewers |

**Main limitation.** One training seed, a small clustered validation split that also selected the models, and one laptop that also
generated the load. The only gain that cleared an interval (F to G, +0.0217) cleared the query-resampling interval by
+0.00045 and not the connected-group interval, so no reliable improvement was established.

![Compare view: BM25 (A) beside the fine-tuned hybrid (E) on a SciFact validation query](docs/screenshot.png)
*Real capture of the compare view running the real pipeline (A on the left, E on the right; validation query; headless Edge,
2026-12-24). It shows rank changes, stage timings and each column's weights fingerprint.*

[Quick demo](#quick-demo-no-models) · [Reviewer path](#five-minute-reviewer-path) · [Results](#results) · [Failure case](#failure-case-and-recovery) · [Architecture](#architecture) · [Scale study](docs/scale_experiment.md) · [Commands](docs/setup.md) · [Evidence](#evidence)

## Results

Everything below is generated from saved run files; `python -m evidence_search.evidence --check` fails if this block drifts from them.

<!-- evidence:start -->
| variant | historical **test** nDCG@10 (300 queries) | **validation** nDCG@10 (121 queries) | HTTP P95, concurrency 1 (ms) | successful requests behind that P95 |
|---|---|---|---|---|
| **A** BM25 | 0.6708 | 0.7084 | 13 | 24,174 over 3 runs |
| **E** BM25 + fine-tuned dense (RRF) | 0.6988 | 0.6553 | 38 | 6,739 over 3 runs |
| **F** E + pretrained cross-encoder (top 20) | 0.7005 | 0.6873 | 2,186 | 98 over 3 runs |
| **G** E + fine-tuned cross-encoder (top 20) | 0.7233 | 0.7090 | 2,389 | 96 over 3 runs |

Sources: test = `runs/20261223-141650-final-eval-89499e7eaef6` (historical aggregate, scored once, unchanged); validation = `runs/20261224-160344-decision-check-4e44b146f98a`; latency = `runs/20261224-124343-serving-benchmark-219a80c173bc` (median of the per-run P95 over 3 x 60 s runs, one server process per variant, load generator on the same laptop).

**Index-only scale study** (not SciFact, not an API latency): `runs/20261224-scale-test-100k`.

| 100,000 Quora questions, 1,000 separate query texts | batch-one P50 (ms) | mean top-10 overlap with exact | build (s) | serialized (MiB) |
|---|---|---|---|---|
| FAISS IndexFlatIP (exact) | 16.41 | 1.000 | 0.1 | 146 |
| FAISS HNSW, M=32, efConstruction=200, efSearch=64 | 0.56 | 0.997 | 41.4 | 172 |

Query encoding (MiniLM, batch of one) is paid separately: P50 11.8 ms. MiB = 2^20 bytes. Overlap measures agreement with exact search, not relevance.
<!-- evidence:end -->

**Why two quality columns.** The 300-query *test* column answers "how did the frozen choices do once on official held-out data"
(scored once, historical, never used to pick anything). The 121-query *validation* column is what the selection used, so it answers
"which variant was chosen and why", and it is optimistic by construction. Their rankings disagree (E is worse than BM25 on
validation and better on test), which is why neither is read as a general claim. Latency comes from a third, separate measurement.
G's HTTP latency was unmeasured in the original decision; the 2,389 ms figure is new. Corrections to earlier wording:
[clarifications](docs/clarifications.md). Nothing here describes production traffic or other hardware.

## Quick demo (no models)

A 14-document invented fixture, BM25 only, no downloads. The page says OFFLINE FIXTURE DEMO and Compare refuses identical pipelines.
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

## Cited answers (optional)

`POST /v1/answer` (and the "Answer with sources" button) retrieves with the existing default, cuts the top abstracts into complete
passages with stable ids and character spans, proposes short claims, and releases a claim only after its references resolve against
that request's passage map and an automatic support check passes. Otherwise it abstains. Search is unchanged and keeps working
if answering fails.

```powershell
.\.venv\Scripts\python -m evidence_search.demo          # supported answer, abstention, verifier outage (offline fixture)
.\.venv\Scripts\python tasks.py serve                   # http://127.0.0.1:8000 , press "Answer with sources"
```
Offline demo output (14 invented fixture abstracts; **extractive**, no model, no network; the outage uses a labelled test double):

| Question | Status | What you see |
|---|---|---|
| does dietary fiber intake increase gut microbiome diversity | `answered` | the sentence "Higher dietary fiber intake increased gut microbiome diversity over eight weeks." cited to `d08#p0` (chars 0-80), exact quote |
| does lunar gravity change origami folding | `insufficient_evidence` | no claim; the retrieved passages are listed |
| same question, verifier down | `verification_unavailable` | no unchecked claim; passages listed; `/v1/search` still 200 |

The default is extractive (verbatim sentences). A provider adapter for any OpenAI-compatible endpoint is off unless
`EVIDENCE_GENERATOR_URL` and `EVIDENCE_GENERATOR_MODEL` are set (non-loopback hosts also need `EVIDENCE_ALLOW_EXTERNAL_GENERATOR=1`).
One real local model was run through it: Qwen2.5 3B via Ollama, on the development set and in a live HTTP drill
([local_llm_experiment.md](docs/local_llm_experiment.md)). Set `EVIDENCE_GENERATOR_PROMPT=answer-prompt-2` to reproduce the
published candidate (the default is `answer-prompt-1`). It did not beat extractive, so generation stays opt-in. Outcomes are
distinct (`answered`, `insufficient_evidence`, `conflicting_evidence`, `declined_out_of_scope`, `generator_unavailable`,
`verification_unavailable`, `blocked`) and a fallback is always labelled. The default support check is a heuristic; an NLI entailment verifier is available opt-in (`EVIDENCE_VERIFIER=nli-tolerant`, see
[rag_upgrade.md](docs/rag_upgrade.md)). Either way the verdict is labelled unreviewed.

| Topic | Result (details and run directories in the linked page) |
|---|---|
| Independent audit response | every audit finding reproduced, fixed and pinned by tests; what remains pending (no reviewer data): [review_response.md](docs/review_response.md), [pr6_audit_response.md](docs/pr6_audit_response.md), [generator_setup.md](docs/generator_setup.md) |
| Guardrails | 15 scripted regression cases, 0 violations; 528 tests in the suite in total, 2 of them opt-in real-model checks that skip without a server; control-to-test table, threat model, remaining risks: [guardrails.md](docs/guardrails.md) |
| Answer quality (development set, 29 author-written cases on invented abstracts, **not held-out, not human-reviewed**) | extractive-2: 19/19 correct, 0 unsupported citations shown, 8/8 correct abstentions, answer rate 19/27. The first version scored 15/19 with 6 unsupported pairs: [answer_evaluation.md](docs/answer_evaluation.md), [feedback_regression.md](docs/feedback_regression.md) |
| Release comparator | `pass` / `fail` / `insufficient_evidence` against rules in `configs/answer_criteria.json`; verdict on the two runs: pass with a "development-set evidence" note |
| Caching | exact-match embedding and result caches, **off by default**: result hits cost ~0.2 ms, P95 did not move, repeat rate in real use is unknown: [caching_decision.md](docs/caching_decision.md) |
| Incremental ingestion | see [ingestion.md](docs/ingestion.md) |

Pending (needs people): independently reviewed questions (a blinded packet and protocol are ready:
[review_protocol.md](docs/review_protocol.md)), a held-out split, and real feedback.

## Real SciFact setup (needs models and indexes)
```bash
pip install -c requirements/constraints-ml.txt -e ".[dev,ml,onnx,bench]"
python tasks.py fetch-models      # public base models at pinned revisions, sha256-verified
python tasks.py doctor            # lists missing artifacts and the command that creates each
python tasks.py serve-scifact     # variants A, B, D1, E, F, G; refuses mismatched weights or indexes
```
Training, benchmarks and the scale study: [docs/setup.md](docs/setup.md). Docker (`lite` offline demo, `ml` with read-only
mounts): [docs/deploy.md](docs/deploy.md). A missing or mismatched model stops startup with an error; the server never falls
back to the fixture under a trained label.

## Five-minute reviewer path
1. `python tasks.py smoke` prints `smoke: OK [offline fixture]`.
2. `python -m evidence_search.demo` shows a cited answer, an abstention and a verifier outage; `python -m evidence_search.selfcheck --spawn` passes the HTTP checks (UI, examples, report, health, metrics, search, a clean 503).
3. `python -m evidence_search.evidence --check` confirms the results block above matches the saved runs.
4. `python -m evidence_search.decisions --render runs/20261224-160344-decision-check-4e44b146f98a/result.json --out <temp file>`
   re-renders the paired-interval report without loading any model.
5. Read [decision_check.md](docs/decision_check.md), then [serving_benchmark.md](docs/serving_benchmark.md).
6. With the real artifacts: `python tasks.py serve-scifact` and Compare A against E on an example (live inference).

## Failure case and recovery
*Ranking failure.* Validation query 211, "COPI coatmer is involved in viral replication." The one relevant paper is BM25 rank 1 and
E rank 17 (still inside E's top 100), so nDCG@10 drops from 1.0 to 0; G, which reranks E's top 20, puts it first. The ranks are
observed in saved runs and pinned by a test; the explanation (dense similarity favouring generic viral-replication papers over the
rare token) is a hypothesis ([decision_check.md](docs/decision_check.md)).
*Serving failure.* With `EVIDENCE_ENABLE_ADMIN=1` the local drill injects 40 worker exceptions and an unavailable mode: explicit
requests get 503, `auto` falls back visibly, `es_inflight` returns to 0 and readiness stays 200.
*Bad model bundle.* A config whose weights pin or index does not match refuses to start, so no request is served from it. Rolling back
means starting with the previous config ([deploy.md](docs/deploy.md#rollback)). The test of this runs in-process against real weights;
it is not a live deployment.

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
| design notes (split, negatives, fusion, overload) | [docs/design_notes.md](docs/design_notes.md) |
| optional second-seed protocol (not run) | [docs/second_seed_protocol.md](docs/second_seed_protocol.md) |
| audit of the previous release pass | [docs/finish_audit.md](docs/finish_audit.md) |
| cited-answer guardrails, threat model | [docs/guardrails.md](docs/guardrails.md), [docs/answer_rubric.md](docs/answer_rubric.md) |
| answer evaluation, failure and fix | [docs/answer_evaluation.md](docs/answer_evaluation.md), [docs/feedback_regression.md](docs/feedback_regression.md) |
| caching decision | [docs/caching_decision.md](docs/caching_decision.md) |
| incremental ingestion and recovery | [docs/ingestion.md](docs/ingestion.md) |
| release review for the answer work | [docs/release_review.md](docs/release_review.md) |
| RAG upgrade: NLI verifier, sentence-handle citations, query side, streaming, component metrics, what did not help | [docs/rag_upgrade.md](docs/rag_upgrade.md) |

## Limitations
Small, clustered validation split; one seed; laptop hardware with the load generator on the same host; the official test set was
inspected once; D1 epoch 3 never ran (interrupted); SciFact judgments are sparse, so unjudged relevant papers count as misses;
the screenshot and examples come from the validation split; no live deployment exists. For answers: one 3B local model was measured on a development set and lost to extractive; no hosted model was used; the default support check is a heuristic (the opt-in NLI verifier was measured on 36 author-written pairs only); the real generator misses answerable questions because it proposes no claim, which no harness change fixes; the answer evaluation is a development set written by the author (no independent reviewer).

## Continuous integration
Pushes and pull requests run lint, the unit and HTTP tests, the offline smoke test, a wheel build checked from an empty directory, a Docker
`lite` smoke test and a Docker `ml` build. The badge above is the live status of the default branch. A green image build does not show that neural
inference works: real-weight tests (`tests/test_variants_real.py`, `REQUIRE_REAL_ARTIFACTS=1`) run only in the manual `real-model` job on a
self-hosted runner that has the artifacts, and locally. The badge reflects the latest run on `main`. CI results for later commits are shown only when they have been pushed and have run.
