# Release review: cited answers, guardrails, caching, ingestion

> **Historical record.** This page describes the state before the local-model run. The current measured status is in
> [local_llm_experiment.md](local_llm_experiment.md) and [pr6_audit_response.md](pr6_audit_response.md); numbers below are not updated.

Reviewed revision: working tree on top of `7c802a11bd3bb61189fadfb04287f3408110ca8c` (nothing staged or committed).
Date of the runs: 2026-12-26 (machine clock). Everything is local CPU; no paid call, cloud change, external inference or push.

## Verdict

**Release candidate for the offline, extractive answer feature and its guardrails: recommend proceeding to a pull request.**
**Not a release for any claim about generated answers or answer quality on independent data.** Three things block that and only
you can unblock them (see "Blocked").

| Gate | Result |
|---|---|
| Deterministic safety (regression suite + offline tests) | **pass**: 15 scripted regression cases, 0 violations; answer, eval, cache, ingest and feedback tests pass |
| Answer comparator (`configs/answer_criteria.json`) | **pass** on the development set, flagged "development-set evidence" (not held-out, not human-reviewed) |
| Real generator behaviour | **pending** (none approved or installed) |
| Independent human-reviewed set | **pending** (none exists; none invented) |
| Docker images | **blocked this run**: Docker Desktop was not running |

## Implemented, verified, blocked, optional

| Item | State | Evidence |
|---|---|---|
| `POST /v1/answer`, UI "Answer with sources", typed statuses, shared retrieval + admission, no internal HTTP | implemented, verified | `tests/test_answer.py` (40 tests), `selfcheck --spawn` 17/17, `python -m evidence_search.demo` |
| Passages with stable ids and exact char spans from canonical text | implemented, verified | `rag/passages.py`; tests assert `doc.text[start:end] == quote` |
| Extractive baseline; provider adapter (OpenAI-compatible, off by default) | implemented; adapter verified **only against a local stub** | `test_provider_adapter_against_local_stub` |
| Guardrails (reference resolution, support rubric, redaction, limits, scope, approval, recovery drill) | implemented, verified | [guardrails.md](guardrails.md) control-to-test table |
| Versioned prompt/schema, frozen criteria, run manifests, comparator (pass/fail/insufficient) | implemented, verified | `prompts/`, `schemas/`, `tests/test_answer_eval.py` incl. a deliberate regression and an incomplete run |
| Reviewed-set importer + blank rubric | implemented, tested with synthetic rows only | no reviewed data exists |
| Feedback to regression workflow | implemented, synthetic input only | [feedback_regression.md](feedback_regression.md) |
| Caching (embedding, result), prompt-prefix ordering | implemented, measured (E, G), **off by default** | [caching_decision.md](caching_decision.md) |
| Incremental ingestion, resume, rollback, quarantine, approval | implemented; 3 datasets measured (5,183; 10,000; 100,000) | [ingestion.md](ingestion.md) |
| Real-model answer behaviour, model-judge agreement, prompt caching counters, cost | **blocked** | needs an approved generator |
| 40 to 60 independently reviewed questions, held-out result | **blocked** | needs reviewers |
| Docker `lite`/`ml` rebuild with the new code | **blocked this run** | Docker Desktop not running |
| Second reranker seed (`docs/second_seed_protocol.md`) | optional, not run | needs compute approval |

## Commands and outcomes (local, Windows 11, `.venv` Python 3.12)

| Command | Outcome |
|---|---|
| `ruff check .` and `ruff format --check .` | clean (102 files) |
| `pytest -q -rs` with `REQUIRE_REAL_ARTIFACTS=1 HF_HUB_OFFLINE=1` | **266 passed, 0 skipped** (the earlier baseline was 179 passed; 87 new) |
| clean light venv built from `requirements/constraints-light.txt` on a copy of the tree | 227 passed, 19 skipped; every skip names its reason (missing real artifacts, or torch / sentence-transformers / ir_measures / faiss not installed) |
| wheel built from that copy, installed into a fresh runtime-only venv, run from an empty directory | `evidence_search.demo` OK, `selfcheck --spawn` 15/15 (this was before the two answer checks were added; the repo run is 17/17) |
| `python -m evidence_search.smoke` | `smoke: OK [offline fixture]` (now includes the demo) |
| `python -m evidence_search.evidence --check` | README results block matches the saved runs: **no historical table drifted** |
| protected-artifact hashes (267 files under `runs`, `artifacts/serving`, `final_eval.lock`, `data`, `models`, `index`) | **0 changed or removed**; only new run directories added (`progress/hashes_before_rag.txt` vs `hashes_after_rag.txt`) |

Local tests above are **not** remote CI. No push was made, so the new CI steps (demo, answer evaluation + comparator in the fast
job; demo from the wheel) have not run on GitHub.

## Defects found and fixed during this work (observed, then fixed with a test)

1. Extractive v1 answered off-topic and wrong-population sentences (15/19 correct, 6 unsupported pairs on the dev set): fixed with
   rarity-weighted coverage and a population filter; before/after in [answer_evaluation.md](answer_evaluation.md).
2. The evaluation scorer mis-scored a two-sided conflict case (a fact matched the wrong claim): scoring now accepts any claim with
   the same content words and polarity.
3. `/v1/answer` crashed at startup for registries whose searcher has no `.docs` (14 existing tests caught it): answers now return
   `503 blocked/no_corpus` while search is unaffected.
4. `python -m evidence_search.demo` imported an HTTP test client and failed from a runtime-only wheel install: the demo now calls the
   ASGI app directly (`test_demo_runs_without_an_http_client_library`).
5. A Windows `PermissionError` on an atomic rename during a long ingestion run: short retry, test with a flaky `os.replace`.
6. My own mistake, disclosed: while discarding a failed benchmark run I deleted the three successful ingestion-run directories with a
   too-broad `rm`. They were this session's own outputs, not historical artifacts (the protected-hash check confirms nothing else
   changed), and all three benchmarks were rerun from scratch; the numbers in the docs come from the rerun.

## Remaining risks

Heuristic support check; no real generator tested; scope check missed 1 of 10 personal-medical phrasings; extractive answers are
on-topic sentences, not answers (see the real-corpus observations in answer_evaluation.md); dev-set numbers are optimistic because
the fix was tuned on them; caching benefit rests on an assumed repeat rate; ingestion numbers are one run per dataset on one laptop;
in-process rate limits.

## Next decision

Approve one local or hosted generator for a **single** behavioural run on the development set (`evalrun run --generator provider`),
or arrange the 40 to 60 reviewed questions. Either unblocks the next verdict; neither is needed to merge the offline feature.

## Resume bullet (measured facts only)

"Built a cited-answer layer for a SciFact search service: answers are released only after every citation resolves to an exact stored
passage and a support check passes, otherwise it abstains; wrote 80 offline tests and a pass/fail/insufficient-evidence release
comparator, found and fixed an off-topic-answer defect (15/19 to 19/19 correct on a 29-case development set), and built an incremental,
resumable, rollback-safe embedding pipeline verified on 100,000 documents (0 re-embeddings on an identical rerun)."

---

# Addendum: independent audit round (2026-12-27)

Findings, fixes and before/after reproduction: [review_response.md](review_response.md). Generator plan: [generator_setup.md](generator_setup.md).

| Check (local, Windows, `.venv`) | Outcome |
|---|---|
| `pytest -q -rs`, real artifacts required, offline | **343 passed, 0 skipped** (was 266; +75 audit regressions, +2 earlier) |
| `ruff check .`, `ruff format --check .` | clean (106 files) |
| `smoke`, `demo`, `selfcheck --spawn` (17/17), `evidence --check` | all OK |
| Docker `lite` rebuilt on the new code, `selfcheck --url` 17/17, `demo` inside the container | OK |
| Docker `ml` rebuilt on the new code, real artifacts mounted read-only, variants A,E | `selfcheck --url --real` 16/16 passed; `/v1/answer` returned a cited extractive answer from the real index (CPU) |
| Protected artifacts (267 files) hashed before and after | 0 changed or removed |
| Remote CI | not run (nothing pushed) |

Verdict: the audit's defects are fixed and pinned by tests; the extractive release candidate stands. A generated-answer or
quality claim is still **not** supported: no real model has run and no reviewer data exists. Next decision: approve the ~2 GB local
model download (Qwen2.5-3B via Ollama) for one development-set run, and/or arrange the 40 to 60 reviewed questions.

---

# Addendum 2: local-LLM round (2026-12-27)

Protocol, blocker and results: [local_llm_experiment.md](local_llm_experiment.md). Review tooling: [review_protocol.md](review_protocol.md).

| Item | State |
|---|---|
| Trust fixes (enclosing sentence, citation relevance, role reversal, counted entity, exact conversions, on-the-question) | implemented, tested through `engine.compose` (23 tests; 14 of them fail on the previous revision, the rest are positive controls) |
| Harness repairs (outages over all 81 measured attempts, passage ids, one-sided conflicts, pinned regression corpus, evidence digest, scoring version) | implemented, tested (20 tests) |
| Reviewed-data importer (evidence rules, disagreement, shared-evidence split, held-out count gate) and blinded review tooling | implemented, tested with synthetic rows; **no human review exists** |
| Fresh extractive baseline and `extractive-2.1` conflict fix | measured on the development set: `runs/20261227-112829-answer-eval-0cdc45b6d0fc`, `runs/20261227-113200-answer-eval-68ce4780cf08`, comparator **pass** (development evidence) |
| Real Qwen2.5 3B run, generated-vs-extractive comparison | **done** (after authorization): see [local_llm_experiment.md](local_llm_experiment.md); generated mode fails the comparator, extractive stays default |
| `pytest -q -rs`, real artifacts required | 399 passed, 2 skipped (the two opt-in real-model tests, reason printed) |
| ruff check / format, smoke, evidence --check, selfcheck --spawn (17/17) | all clean / OK |

Generation stays opt-in and extractive stays the default: there is no measurement that would justify changing either.
