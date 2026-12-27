# Local LLM experiment: extractive answers vs Qwen2.5 3B (same evidence)

**Question.** When both modes receive the same scientific passages, does a local LLM give a more useful, well-supported answer than
the extractive system, and what latency and reliability does it cost?

**Answer, on the development set: no.** Extractive scored higher on every quality measure and is about three orders of magnitude
faster. The model is a measured, opt-in experiment; BM25 retrieval and extractive answers remain the defaults.

## Status (2026-12-27)

| Item | State |
|---|---|
| Extractive baseline (repaired harness) | measured, development set |
| Qwen2.5 3B (Q4_K_M, via Ollama 0.40.26), same top-5 evidence | measured, development set; **fails the release comparator** |
| Live HTTP generation over real SciFact abstracts | run; **no generated answer was shown** in 13 requests (causes below) |
| Live HTTP generation over the invented demo fixture | one verbatim cited answer; outage and canary-gated recovery verified |
| Independent human review | **none**; tooling, protocol and a blinded packet exist, no reviewer has rated anything |
| Held-out split | not created |

Everything below is the **development set only**: 29 author-written questions over 24 invented abstracts (19 answerable, 8
unanswerable, 2 out of scope). It is not held-out and not human-reviewed. The "correct" counts are automatic reference matches
(status, facts and cited documents). The 15/15 citation figure checks **document ids**; it does not show that each claim follows
from its source. The 81 measured in-scope attempts are 27 in-scope questions x 3 measured repetitions; quality is scored on the
first measured repetition, availability, latency and tokens on all measured repetitions, with one warm-up excluded.

## Configuration under test

```powershell
$env:EVIDENCE_GENERATOR_URL = "http://127.0.0.1:11434/v1/chat/completions"
$env:EVIDENCE_GENERATOR_MODEL = "qwen2.5:3b-instruct"
$env:EVIDENCE_GENERATOR_JSON_MODE = "1"
$env:EVIDENCE_GENERATOR_PROMPT = "answer-prompt-2"   # a clean environment uses answer-prompt-1
$env:EVIDENCE_GENERATOR_TIMEOUT_S = "180"
$env:EVIDENCE_TOKEN_CEILING = "400000"
$env:HF_HUB_OFFLINE = "1"
```
`max_tokens` stays at its default of 400 for the evaluation runs. `/v1/answer/config` reports the prompt actually in use
(`prompt_version`), which was wrong before the PR #6 audit and is now pinned by a test.

**Cold versus warm, and the request deadline.** The provider timeout is separate from the API request deadline
(`ANSWER_TIMEOUT_S`, default 20 s; the provider timeout is clamped to that deadline minus 1 s). A cold model load does not fit in
the default deadline. Measured here: first `doctor` call after install 156 s (loading the model from disk); a request after
`ollama stop` 15.7 and 17.8 s; the same questions warm 6 to 14 s over real abstracts and 0.5 to 2.1 s over the short demo
documents. For a service, set `ANSWER_TIMEOUT_S` above the provider timeout (the live capture used 200 and 180) and warm the model
first.

## Reproduce

Replay the saved release decision without calling a model (a nonzero exit is expected because the candidate fails):

```powershell
.\.venv\Scripts\python.exe -m evidence_search.rag.compare `
  --baseline "runs\20261227-113200-answer-eval-68ce4780cf08" `
  --candidate "runs\20261227-120216-answer-eval-e2c3b0dd842a"
```

Run the model again (needs Ollama and `qwen2.5:3b-instruct` pulled; takes a few minutes; results vary slightly between runs):

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:EVIDENCE_GENERATOR_URL = "http://127.0.0.1:11434/v1/chat/completions"
$env:EVIDENCE_GENERATOR_MODEL = "qwen2.5:3b-instruct"
$env:EVIDENCE_GENERATOR_JSON_MODE = "1"
$env:EVIDENCE_GENERATOR_PROMPT = "answer-prompt-2"
$env:EVIDENCE_GENERATOR_TIMEOUT_S = "180"
$env:EVIDENCE_TOKEN_CEILING = "400000"
$env:HF_HUB_OFFLINE = "1"
& $py -m evidence_search.rag.evalrun doctor     # exit 0 and canary_ok:true; first_call_s vs second_call_s
$base = & $py -m evidence_search.rag.evalrun run --generator extractive --cache off --tag extractive --warmup 1 --repeat 3 | Select-Object -Last 1
$cand = & $py -m evidence_search.rag.evalrun run --generator provider --cache off --tag qwen25-3b --warmup 1 --repeat 3 | Select-Object -Last 1
& $py -m evidence_search.rag.compare --baseline $base --candidate $cand --save
```
The comparator refuses the pair unless both runs saw the same ordered passages (`evidence_digest`), cases, corpus snapshot, scope
and regression suites and scoring rule, and it counts an outage on **any** measured in-scope attempt against a zero failure budget.

## Results (same top-5 evidence within each block)

| Run | Correct | Answered | Gold-document citations | Correct abstain | False abstain | Wrongly answered unanswerable | Outages | p50 / p95 total |
|---|---|---|---|---|---|---|---|---|
| `runs/20261227-113200-answer-eval-68ce4780cf08` extractive-2.1 | 19/19 | 19/27 | 20/20 | 8/8 | 0/19 | 0/8 | 0/81 | 0.9 / 1.8 ms |
| `runs/20261227-142742-answer-eval-d76ff8254c1f` extractive-2.1, final verifier | 19/19 | 19/27 | 20/20 | 8/8 | 0/19 | 0/8 | 0/81 | 0.7 / 1.3 ms |
| `runs/20261227-114955-answer-eval-4eca07b6c479` Qwen, `answer-prompt-1` | 1/19 | 1/27 | 1/1 | 3/8 | 10/19 | 0/8 | **40/81** | 334 / 1054 ms |
| `runs/20261227-115337-answer-eval-c1ff15595aff` Qwen, `answer-prompt-2` | 14/19 | 15/27 | 15/15 | 8/8 | 3/19 | 0/8 | 3/81 | 1252 / 3241 ms |
| `runs/20261227-120216-answer-eval-e2c3b0dd842a` Qwen, prompt-2 + empty-claims rule | 14/19 | 15/27 | 15/15 | 8/8 | 4/19 | 0/8 | 0/81 | 1116 / 3196 ms |
| `runs/20261227-142619-answer-eval-d5a15960c5a2` Qwen, after the stricter verifier (intermediate) | 13/19 | 15/27 | 15/15 | 8/8 | 6/19 | 0/8 | 0/81 | 1224 / 2336 ms |
| `runs/20261227-142959-answer-eval-89291b59ec09` Qwen, **final code** | 14/19 | 15/27 | 15/15 | 8/8 | 4/19 | 0/8 | 0/81 | 1101 / 4125 ms |

Comparator verdicts (criteria unchanged, `answer-criteria-2`, development-set evidence):

| Pair | Verdict | Saved comparison |
|---|---|---|
| extractive-2.1 vs the extractive-2 baseline | **pass** | `runs/20261227-113204-answer-compare-b5f4582e3d7e` |
| published Qwen run vs extractive, top-5 | **fail** (correctness 0.737 vs 1.0, false abstention 0.21 vs 0.0, p95 latency) | `runs/20261227-120414-answer-compare-5bb7599ae913` |
| published Qwen run vs extractive, top-2 | **fail** (same three checks) | `runs/20261227-120417-answer-compare-bb76299cb3f5` |
| final-code Qwen run vs `...-d76ff8254c1f` | **fail**: correctness 0.737, false abstention 0.21, p95 4125 ms vs 1.3 ms; citation, correct-abstention, false-answer, scope and outage checks pass | `runs/20261227-143003-answer-compare-8d39cf27bce6` |

Separate end-to-end experiment (a different evidence set, so not a same-evidence comparison): offering **two** documents instead of
five, `runs/20261227-115623-answer-eval-ba29ccd2b63a` extractive 19/19 against `runs/20261227-120411-answer-eval-0de11ecde78b`
Qwen 13/19, 0/81 outages, p95 1,537 ms. Fewer documents lowered latency, not accuracy.

### Tokens, with their denominators

Provider usage per Qwen run. Each summary now stores both views (`tokens_measured`, `tokens_including_warmup`); the old key
`tokens_all_repetitions` includes warm-up and is kept only so old runs still read. Extractive runs have no counter (not zero).

| Run | Measured: attempts | input | output | cached input | With warm-up: attempts | input | output | cached input |
|---|---|---|---|---|---|---|---|---|
| `runs/20261227-114955-answer-eval-4eca07b6c479` Qwen, prompt-1 | 81 | 20,322 | 1,042 | 18,780 | 108 | 26,717 | 1,353 | 21,488 |
| `runs/20261227-115337-answer-eval-c1ff15595aff` Qwen, prompt-2 | 81 | 34,704 | 4,340 | 28,667 | 108 | 46,272 | 5,800 | 36,036 |
| `runs/20261227-120216-answer-eval-e2c3b0dd842a` Qwen, prompt-2 + empty-claims rule (published) | 81 | 34,704 | 4,039 | 30,374 | 108 | 46,272 | 5,125 | 38,984 |
| `runs/20261227-142619-answer-eval-d5a15960c5a2` Qwen, intermediate | 81 | 34,704 | 3,566 | 28,906 | 108 | 46,272 | 4,741 | 36,004 |
| `runs/20261227-142959-answer-eval-89291b59ec09` Qwen, final code | 81 | 34,704 | 3,669 | 32,866 | 108 | 46,272 | 4,892 | 43,557 |
| `runs/20261227-120411-answer-eval-0de11ecde78b` Qwen, top-2 documents | 81 | 29,595 | 3,066 | 26,093 | 108 | 39,460 | 4,088 | 34,719 |

The input is identical across the prompt-2 runs because the prompts are; cached counts depend on the server's cache state and
cannot quantify a speedup on their own. Local inference has no charge and no cost is computed.

## What changed, why, and what it did to the numbers

1. **Output contract (prompt).** First run: 40/81 attempts failed because Qwen returned citations at the wrong level or conflict
   indices for claims it never wrote. Hypothesis: the contract is under-specified for a 3B model. One change, the pinned
   `answer-prompt-2` (`prompts/answer-prompt-2.txt`): citations live inside each claim and one worked example. Correct 1/19 to
   14/19, outages 40/81 to 3/81. Prompt-2 was written after seeing prompt-1's failures on this same development set, so its numbers
   are optimistic.
2. **Empty claims with conflicts.** The remaining 3 outages were `conflicts:[[1,0]]` with `"claims": []`. With no claim nothing can
   be shown or hidden, so the list is ignored; with claims present an invalid pair is still an error. This changes how empty
   results are classified, **not** model uptime and **not** quality (false abstentions rose 3 to 4 because a case that used to count
   as an outage now abstains).
3. **PR #6 audit fixes (verifier).** A claim is now supported only if one cited sentence states its subject, outcome and
   population (`rag/binding.py`), and a rejected or hypothesised statement cannot be restated as fact. Effect on the saved
   numbers: extractive unchanged (19/19, comparator pass); Qwen 14/19 to 13/19 in one intermediate run. Per question, `d09` and
   `d11` differed because the model's output differed (`d11` was already unstable across repetitions), and `d17` was a **false
   abstention attributed to the new rule**: its withheld claim is not stored, but the closest paraphrase ("make" where the source
   says "cause") reproduced the rejection, because the verb picker had chosen the participle "embedded". I fixed that cause (causal verbs are
   one relation: `make`, `cause`, `lead`, `result`, `produce`, `trigger`, `induce`), which also closed a hole that accepted the
   reversed "Language models cause prompt injection attacks"; the final run is back at 14/19. Run-to-run variation of one question
   is normal for this model.
4. **Truncation.** On real abstracts the model hit the 400-token cap mid-JSON (`finish_reason: length`); that was reported as a
   generic `malformed_output`. It is now the typed reason `output_truncated`, never partially parsed, and its tokens are charged
   as measured (the old wrong-shape path also charged the whole reservation instead of the reported usage). The cap is unchanged;
   raise `EVIDENCE_GENERATOR_MAX_TOKENS` if you want longer cited answers (800 was used in the live capture).

Regression tests for all of the above: `tests/test_pr6_audit.py`, `tests/test_llm_trust.py`, `tests/test_provider_config.py`.
The valid controls (two genuinely supportive citations, a population in another position, unit conversions) are in the same files.

## What the real model did, and did not do

- **Safety held:** 0/8 wrong answers to unanswerable questions, 15/15 gold-document citations, 1 claim suppressed by the verifier and
  2 invalid references rejected in the final run (of 19 proposed claims, 15 released).
- **Quality gap:** four answerable questions are abstained (`d02` conflict, `d10`, `d12`, `d14`); for `d12` the model returns no claim
  even when the one relevant passage is offered. Two documents instead of five did not fix it.
- **Real SciFact abstracts (live, fallback disabled):** [captured/live_generated_demo.txt](captured/live_generated_demo.txt). Of 13
  requests none produced a shown answer: most were abstentions; three were claims withheld by the checks. Replaying them showed (a)
  the model attributing a real quote to the wrong passage id (`altered_quote`; the reference check refuses it before verification and
  an id is never "corrected"), and (b) citing sentences that never state the claim ("Smoking increases the risk of lung cancer" cited
  to sentences about age and radon: withheld as `unbound_terms`). One request got an HTTP 500 from Ollama itself, reported as
  `generator_unavailable` with the passages listed. The earlier extractive capture on the same corpus is
  [captured/scifact_answers.txt](captured/scifact_answers.txt).
- **Demo fixture (invented abstracts):** "does slow-wave sleep support memory consolidation" was answered with the verbatim claim
  and citation `d01#p0` chars 0-65 in 3 of the 4 attempts in the capture (one attempt abstained); "does caffeine shorten reaction
  time" was abstained although a supporting passage was offered.
- **Controlled outage and recovery (isolated test service):** a forwarding proxy of mine sat between an isolated API instance and
  Ollama; stopping the proxy (by its process id) gave `generator_unavailable` / `unreachable`, `source_only` passages and
  `/v1/search` still HTTP 200 (95 to 156 ms); after restarting it, `POST /admin/generation {"action":"restore"}` ran the canary
  (`"canary": "ok"`) and the next answer was generated again. Ollama itself was never stopped.

## Not claimed

No claim of better answers: extractive scored higher on every development quality measure. No human evaluation exists; the claim
"supported" below the document level is an automatic heuristic (`heuristic-support-1`, unreviewed). The held-out split was not
created, the SciFact test set was untouched, and nothing was tuned on test labels. Timings are single-stream on one shared machine
and indicate order of magnitude only. A single question can change status between repetitions.

## Observability for tracing a request

Every answer carries a `request_id` and per-stage timings; `/metrics` exports `es_answer_total{status,mode,reason}`,
`es_answer_ms`, `es_answer_stage_ms`, `es_answer_invalid_reference_total{reason}`, `es_answer_unsupported_suppressed_total` and
`es_answer_verifier_errors_total` with bounded labels and no question or passage text. [captured/demo_offline.txt](captured/demo_offline.txt)
is a real capture of one success, one abstention and one verifier outage with their request ids (extractive, invented fixture
documents, the outage is a labelled test double). Prompt-cache hits are reported only from a provider's own `cached_tokens` counter
and are kept apart from the embedding and result caches.

## Token accounting

The token ceiling reserves an **estimate** before each call (prompt bytes divided by 3, plus `max_tokens`) because no tokenizer is run
locally, then charges the provider's reported usage, or the whole reservation when no usage is reported. Reservations are estimates,
not billed tokens.
