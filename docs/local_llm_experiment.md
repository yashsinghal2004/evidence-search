# Local LLM experiment: extractive answers vs Qwen2.5 3B (same evidence)

**Question.** When both modes receive the same scientific passages, does a local LLM give a more useful, well-supported answer than
the extractive system, and what latency and reliability does it cost?

## Status: measured on the development set (2026-12-27)

Ollama 0.40.26 was installed with `winget` and `qwen2.5:3b-instruct` (Q4_K_M, 1.9 GB) pulled, both with the owner's authorization.
Everything below is the **development set only** (29 invented abstracts, author-written references, 19 answerable / 8 unanswerable /
2 out-of-scope, 3 measured repetitions + 1 warm-up, 81 measured attempts per run). It is not held-out and not human-reviewed.
Settings: `EVIDENCE_GENERATOR_JSON_MODE=1`, timeout 180 s, cache off, `heuristic-support-1` verifier, BM25 retrieval.

| Run (evidence identical within a block) | Correct | Answered | Gold citations | Correct abstain | False abstain | False answers | Outages | p50 / p95 total | Tokens in / out (cached) |
|---|---|---|---|---|---|---|---|---|---|
| **top-5 documents offered** | | | | | | | | | |
| extractive-2.1 `20261227-113200-...-68ce4780cf08` | 19/19 | 19/27 | 20/20 | 8/8 | 0/19 | 0/8 | 0/81 | 1 / 2 ms | none (no model) |
| Qwen2.5 3B, `answer-prompt-1` `...-114955-...-4eca07b6c479` | 1/19 | 1/27 | 1/1 | 3/8 | 10/19 | 0/8 | **40/81** | 334 / 1054 ms | 26,717 / 1,353 (21,488) |
| Qwen2.5 3B, `answer-prompt-2` `...-115337-...-c1ff15595aff` | 14/19 | 15/27 | 15/15 | 8/8 | 3/19 | 0/8 | 3/81 | 1252 / 3241 ms | 46,272 / 5,800 (36,036) |
| Qwen2.5 3B, prompt-2 + moot conflicts `...-120216-...-e2c3b0dd842a` | 14/19 | 15/27 | 15/15 | 8/8 | 4/19 | 0/8 | **0/81** | 1116 / 3196 ms | 46,272 / 5,125 (38,984) |
| **top-2 documents offered** (a different evidence set: a separate experiment) | | | | | | | | | |
| extractive-2.1 `...-115623-...-ba29ccd2b63a` | 19/19 | 19/27 | 20/20 | 8/8 | 0/19 | 0/8 | 0/81 | 1 / 2 ms | none |
| Qwen2.5 3B, prompt-2 + moot conflicts `...-120411-...-0de11ecde78b` | 13/19 | 15/27 | 15/15 | 8/8 | 4/19 | 0/8 | 0/81 | 1066 / 1537 ms | 39,460 / 4,088 (34,719) |

Release comparator (criteria unchanged, `answer-criteria-2`): the best generated run **fails** against the extractive baseline
(`runs/20261227-120216-answer-compare-*`: answer_correctness 0.737 vs 1.0, false_abstention 0.21 vs 0.0, p95 latency; every safety,
citation, abstention and outage check passes). Generation therefore stays opt-in and is **not** a release candidate.

### What the real model showed
1. **First run (prompt-1): 40 of 81 attempts were outages.** Qwen returned `{"claims":[],"citations":[...]}` (citations at the wrong
   level) or conflict indices for claims it never wrote. The harness counted these as outages, not abstentions, which is why the
   headline correctness was 1/19. Hypothesis: the output contract is under-specified for a 3B model. Change (one thing): the pinned
   `answer-prompt-2` (`prompts/answer-prompt-2.txt`) puts citations inside each claim and adds one worked example. Result: correct
   1/19 to 14/19, outages 40/81 to 3/81, and the same evidence.
2. **Remaining outages were `malformed_conflicts`** with `"claims": []` (the model writes `conflicts:[[1,0]]` for a question the
   passages do not answer). With no claims nothing can be released or hidden, so the conflict list is moot. Change: ignore
   conflicts only when there are no claims; out-of-range pairs with claims present are still an error. Result: outages 3/81 to 0/81.
   Regression tests: `tests/test_llm_trust.py::test_conflicts_without_any_claim_are_moot_and_abstain`,
   `::test_out_of_range_conflicts_stay_malformed_when_claims_exist`. This change exposed no quality gain (false abstentions went
   3 to 4 because one previously-counted outage case now abstains), and I report it as a reliability change only.
3. **Quality gap that remains: four answerable questions are abstained** (`d10`, `d12`, `d14`, plus `d02`, where a real conflict was
   proposed with an invalid reference and then suppressed). For `d12` the model returns `{"claims":[],"conflicts":[]}` even when the single
   relevant passage is the only one offered, so this is the model not answering, not a verifier fault. Two passages is not better than five.
4. **Safety held:** 0/8 false answers on unanswerable questions, 15/15 gold-supported citations, 1 claim suppressed by the verifier,
   4 invalid references rejected before display, 0 unsupported claim-citation pairs shown.
5. **Latency and tokens:** generation dominates (p50 about 1.1 s, p95 about 3.2 s per request at 5 documents, against about 1 ms
   extractive). Roughly 46k input and 5k output tokens over 81 measured attempts (about 80% of the input served from the model's
   prompt cache); top-2 cuts p95 to 1.5 s. These are local, CPU/GPU-shared, single-stream numbers for this machine.
6. **Run-to-run variation:** one question changes status across repetitions at temperature 0 (`d11`), so a single repetition can mislead.

### API drill (partial)
`create_app` was run against the real model with `mode=generated`, fallback off. A personal-medical question was declined
(`individual_medical_request`) and an unanswerable one abstained. On the 6-query tiny demo fixture the model answered **0 of 6**
(5 abstentions, 1 `generator_unavailable` before the moot-conflict fix): on that fixture generated mode is less useful than
extractive. `/v1/answer/config` reported `answer-prompt-1` while prompt-2 was in use; fixed
(`tests/test_provider_config.py::test_config_reports_the_prompt_the_provider_actually_uses`). **Not done:** a provider-outage and
fallback drill with the real server stopped, and an HTTP-level latency benchmark; the first call in `doctor` took 156 s (model load
on a cold start), after which calls took about 1 s.

### Not claimed
No claim of better answers: extractive scored higher on every development quality measure. No human evaluation exists. The held-out
split was not created, the SciFact test set was untouched, and no model was tuned on anything but the invented development set
(prompt-2 was designed after seeing prompt-1 failures on that same development set, so these numbers are optimistic for prompt-2).

## Resume commands (fresh Windows PowerShell at the repository root)

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:EVIDENCE_GENERATOR_URL = "http://127.0.0.1:11434/v1/chat/completions"
$env:EVIDENCE_GENERATOR_MODEL = "qwen2.5:3b-instruct"
$env:EVIDENCE_GENERATOR_JSON_MODE = "1"
$env:EVIDENCE_GENERATOR_TIMEOUT_S = "120"      # a cold model load can take a while; steady state is reported separately
$env:EVIDENCE_TOKEN_CEILING = "200000"
$env:HF_HUB_OFFLINE = "1"
& $py -m evidence_search.rag.evalrun doctor     # exit 0 and canary_ok:true, first_call_s vs second_call_s
& $py -m evidence_search.rag.evalrun run --generator provider --cache off --tag qwen25-3b-dev --warmup 1 --repeat 3
& $py -m evidence_search.rag.compare --baseline "runs\20261227-112829-answer-eval-0cdc45b6d0fc" --candidate "<new provider directory>" --save
& $py tasks.py serve                             # same environment; then POST /v1/answer with mode "generated" and allow_extractive_fallback false
```
Before the full run, do a one-question smoke test and read its token and time use; at three repetitions plus a warm-up the run makes
108 provider calls (27 in-scope questions x 4). The comparator refuses the pair
unless both runs saw the same ordered passages (`evidence_digest`), cases, corpus snapshot, scope and regression suites and scoring
rule, and counts an outage on **any** measured in-scope attempt (81 of them) against a zero failure budget.

## What is measured now: the fresh extractive baseline (repaired harness)

Run `runs/20261227-112829-answer-eval-0cdc45b6d0fc` (extractive-2, `--warmup 1 --repeat 3`, caches off, BM25 top 5, 29 development
cases on the 24 invented abstracts; revision `d568f04` plus uncommitted changes, Python 3.12.10, Windows 11, in-process, not HTTP):

| Measure | Value | Note |
|---|---|---|
| Automatic reference match (status, facts, cited ids) | 19/19 answerable | word-overlap proxy, author-written references |
| Exact citation match | 20/20 claim-citation pairs cite a gold document | document level (the dev references list documents, not passages) |
| Correct abstentions / false answers on unanswerable | 8/8 / 0/8 | |
| Unnecessary refusals | 0/27 dev; 0/12 and 1/13 on the two scope suites | |
| Answer coverage | 19/27 scored questions answered | |
| Outages over measured in-scope attempts | 0/81 | |
| Status changes across repetitions | none | deterministic generator |
| Tokens | not applicable (no model) | |
| Latency, in-process | p50 0.09 ms retrieval, 0.09 ms generation, 0.18 ms verification (n=81 each) | not an HTTP figure and not a generation budget |

Real-model column: **pending** (`runs/<provider run>`), same rows plus provider failures, invalid outputs, retries, suppressions,
input/output/cached tokens and per-stage p50/p95 with the cold-load call separated.

## Single-change experiment: what was done (see above)

The plan below was written before the real run; it is kept as written. The changes actually made were the prompt contract and the moot-conflict rule.

After the first real run I will inspect the largest observed difference, state the hypothesis here **before** changing anything
(candidates: a stricter citation instruction, or a smaller evidence budget), change one thing, rerun on the development set, and keep
both runs. A changed evidence budget changes the evidence, so it would be labelled a separate end-to-end experiment, not a same-evidence
comparison. Results are reported even if the change loses.

## Observability for tracing a request

Every answer carries a `request_id` and per-stage timings; `/metrics` exports `es_answer_total{status,mode,reason}`,
`es_answer_ms`, `es_answer_stage_ms`, `es_answer_invalid_reference_total{reason}`, `es_answer_unsupported_suppressed_total` and
`es_answer_verifier_errors_total` with bounded labels and no question or passage text. [captured/demo_offline.txt](captured/demo_offline.txt)
is a real capture of one success, one abstention and one verifier outage with their request ids (extractive, invented fixture documents,
the outage is a labelled test double). Prompt-cache hits are reported only from a provider's own `cached_tokens` counter and are kept
apart from the embedding and result caches; no prefix-cache benefit is claimed without a controlled comparison.

## Token accounting

The token ceiling reserves an **estimate** before each call (prompt bytes divided by 3, plus `max_tokens`) because no tokenizer is run
locally, then charges the provider's reported usage, or the whole reservation when no usage is reported. Reservations are estimates,
not billed tokens. Local inference has no API charge; no monetary cost is computed.
