# Response to the PR #6 review (`Evidence_Search_PR6_Audit.md`)

Reviewed revision `2cf9a12`. Each finding was reproduced with a test that fails on that revision, fixed at its cause, and pinned.
All numbers are development-set (invented abstracts), local, offline unless a section says it used the local Ollama model.
Nothing here is held-out or human-reviewed. No historical score or run was rewritten; new runs are added next to the old ones.

Regression tests: `tests/test_pr6_audit.py` (verifier, review packet, provider truncation), `tests/test_docs_consistency.py`
(stale prose guard). Against the pre-fix source 17 of the 21 first tests fail; the other 4 are valid controls that must keep passing.

## Finding 1: make the published experiment reproducible

| Problem found | Fix |
|---|---|
| README, `guardrails.md`, `answer_evaluation.md`, `demo_90s.md` still said no real model was run | Rewritten to the measured state, linking [local_llm_experiment.md](local_llm_experiment.md). Reports that describe an earlier state (`release_review.md`, `review_response.md`, `generator_setup.md`) carry a "Historical record" banner and are otherwise untouched |
| Setup commands cited a missing baseline (`...112829...`) and omitted the prompt selector | Commands now use the published baseline `...68ce4780cf08` and set `EVIDENCE_GENERATOR_PROMPT` and `EVIDENCE_GENERATOR_TIMEOUT_S`; a replay command that needs no model is given |
| `/v1/answer/config` reported `answer-prompt-1` while prompt 2 was in use | Reports the provider's prompt (test: `test_config_reports_the_prompt_the_provider_actually_uses`) |
| Token total mixed warm-up and measured attempts under the name `tokens_all_repetitions` | Summaries now store `tokens_measured` and `tokens_including_warmup`, each with its attempt count; the old key stays so old runs read. Recomputed for the published Qwen run: 34,704 / 4,039 / 30,374 (81 attempts, measured) and 46,272 / 5,125 / 38,984 (108 attempts with warm-up) |
| Nothing stopped prose and evidence drifting apart again | `tests/test_docs_consistency.py` fails on a cited run directory that is missing or abbreviated, a stale "no real model" claim, a quoted token total that differs from the cited run, or a provider command without the prompt selector |
| Wildcard run path in `clarifications.md` | Full directory name |

Replay of the saved decision (no model; a nonzero exit is expected): the command is in
[local_llm_experiment.md](local_llm_experiment.md#reproduce). It reproduces the failed release decision (correctness, false
abstention, p95 latency).

## Finding 2: unsupported claims passing the heuristic

Reproduced exactly as reported: all four constructed claims were answered through `engine.compose` with the real verifier.

| Source | Claim | Now |
|---|---|---|
| Sleep improved memory in adults. | Training improved memory in adults. | withheld (`unbound_terms`) |
| The hypothesis that training improved memory was rejected. | Training improved memory. | withheld (`qualifier_dropped`) |
| Training improved balance in children and memory in adults. | Training improved memory in children. | withheld (`population_not_bound`) |
| Two sources: "...balance in adults." and "Sleep improved memory in adults." | Training improved memory in adults. | withheld (no single sentence states it) |

**Rule** (`rag/binding.py`, run by the verifier as R4d): some **one** cited sentence must contain the claim's subject and outcome
terms, the sentence's matching verb must be governed by the claim's subject (passive "by" handled), and the population word
nearest the outcome in the source must be one the claim names. A rejected, refuted, disproved or hypothesised statement cannot
be restated as fact. A claim that is verbatim in a cited sentence passes this rule (the other rules still apply). The union of
cited texts is never enough.

**False abstentions, tracked.** Valid controls that must still be answered: plain support, outcome and population stated together,
the population in another position, two genuinely supportive citations (both kept), unit conversions, and causal paraphrases
(`make`/`cause`/`lead`). The extractive baseline is unchanged (19/19, 0 false abstentions, comparator pass). Re-running Qwen found
one false abstention caused by the new rule (the verb picker chose a participle; see the experiment page) which was fixed and
tested; it also closed a hole that accepted the reversed "Language models cause prompt injection attacks". Two of my own
earlier rules had defects found while writing controls: `role_reversal` treated "memory improved **after** training" as a swap
(now sides end at a preposition or time word), and a valid paraphrase pair was refused for it.

**Stated limits.** This is still a word-and-structure heuristic (`heuristic-support-1`, unreviewed). It abstains on paraphrases
it cannot match, it does not understand scope beyond the population list, and "after training" is treated as temporal rather than
causal evidence. A document id is never used as evidence of meaning.

## Finding 3: protecting independent review results

Reproduced with the audit's two-question packet: an omitted question and a duplicated question were accepted as two votes, empty
per-claim ratings counted zero rated claims, and a question both systems abstained on showed no source documents.

| Control | Behaviour now |
|---|---|
| Coverage | every reviewer must rate **every** required question exactly once; an omitted, duplicated or unknown question is rejected; a reviewer/question pair cannot be reused across files; one reviewer id per sheet |
| Ratings | `claims_support_X/Y` must have exactly one entry per displayed claim (`[]` when none); `citations_relevant` must be `null` for an answer without claims. The expected counts come from `key.json`, and an edited answer is detected |
| Evidence | the sheet shows the frozen retrieved passages (ordered, as given to the answer stage) for every question, including both-abstain ones; the two runs must have the same questions, question text and evidence or `make-packet` stops; missing evidence is an error, not a blank |
| Scope | out-of-scope cases stay in the packet (`scope_case: true`) and are counted in the aggregate |
| Honesty | `SYNTHETIC` reviewer ids label the aggregate as a wiring test; synthetic and human sheets cannot be mixed; `--min-reviewers N` |
| Privacy | `private_review/` stays git-ignored; the aggregate holds counts only; blinding is unchanged |

A packet for the final extractive-versus-Qwen runs was prepared under `private_review/pilot1` (29 questions, 2 scope cases, 8
in-scope questions where both abstain, all showing their evidence). Validation was smoke-tested with **synthetic** ratings only;
no reviewer has seen it and no human judgement exists. It is for you to give to independent reviewers
([review_protocol.md](review_protocol.md)).

## Provider behaviour found while doing the live demonstration

* A response cut off by `max_tokens` (`finish_reason: length`) was reported as `malformed_output`. It is now the typed
  `output_truncated`, never partially parsed, and charged by its reported usage. The same change fixed a wrong-shape reply being
  charged the whole reservation instead of its reported usage. Tests: `test_truncated_output_is_a_typed_outage...`,
  `test_wrong_shape_output_charges_reported_usage...`.
* Live results, cold and warm timings, the real-abstract failures and the controlled outage and recovery are in
  [local_llm_experiment.md](local_llm_experiment.md) and [captured/live_generated_demo.txt](captured/live_generated_demo.txt).

## What changed in results

| Result | Before | After | Why |
|---|---|---|---|
| Extractive dev set | 19/19, 0 false abstentions | 19/19, 0 false abstentions | verifier is stricter but verbatim sentences pass; comparator pass |
| Qwen dev set (final code) | published: 14/19, 4/19 false abstentions, 0/81 outages | 14/19, 4/19, 0/81 | an intermediate run was 13/19: `d09`/`d11` model variation, `d17` fixed false abstention |
| Release verdict for Qwen | fail | fail | thresholds unchanged |
| Token totals | one mixed number | two labelled numbers | denominators now explicit |

## Remaining blockers

No independent reviewer data; no held-out split; the 3B model produced no shown answer on real abstracts in 13 requests; the
verifier is a heuristic. Generation stays opt-in and extractive stays the default.
