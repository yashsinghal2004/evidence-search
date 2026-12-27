# Response to the independent audit (`Evidence_Search_Review.md`)

> **Historical record.** This page describes the state before the local-model run. The current measured status is in
> [local_llm_experiment.md](local_llm_experiment.md) and [pr6_audit_response.md](pr6_audit_response.md); numbers below are not updated.

Every finding below was reproduced on the merged code before it was changed, then fixed generally and pinned by tests in
`tests/test_review_fixes.py` (75 tests; 58 of the first 67 fail on the pre-fix source, the other 9 are positive controls that must
keep passing: correct claim answered, valid conflict reported, literature questions allowed).
All results are local, offline and on invented or synthetic data. Nothing here is a held-out or human-reviewed result.

## Reproduction of the audit script (same six checks, before and after)

| Check | Before | After |
|---|---|---|
| correct control | answered, 1 claim | answered, 1 claim |
| invented quote | withheld | withheld |
| wrong span (claim true in the passage, displayed quote is another sentence) | **answered** | withheld |
| wrong unit (12 seconds vs 12 milliseconds) | **answered** | withheld |
| conflict partner with a missing citation | **answered** (other side alone) | withheld |
| malformed conflict pair `[[0]]` | **`ValueError` raised** | `generator_unavailable` / `malformed_conflicts`, no exception |

## Findings

| # | Finding | Fix | Evidence |
|---|---|---|---|
| P1.1 | The support check ran on the whole passage, not the quote shown | The displayed span must itself support the claim. A too-narrow quote is widened to its whole sentence(s) and the citation offsets are updated; a span that still does not support the claim is withheld. Other sentences of the passage can only veto (a sentence that matches the claim as well but contradicts it) | `engine._supported`; tests `test_irrelevant_displayed_span...`, `test_too_narrow_quote...`, `test_contradicting_neighbour...` |
| P1.2 | Numbers were checked as a set across the evidence | `rag/quantities.py`: value, unit (explicit conversions inside one dimension only: ms/s/min/h/day, mg/g/kg, mm/cm/m...), percent vs percentage points, bare counts vs measured units, and the outcome the number is attached to. Ambiguity fails closed | 15 parametrized cases + `test_same_number_attached_to_a_different_outcome...`, `test_numeric_misattribution...` |
| P1.3 | Incomplete conflicts released the other side; a malformed pair raised | Pairs are validated (two distinct non-bool ints inside the claim range) before use; malformed data returns a typed outcome. A partner of any dropped claim (invalid citation, truncated, malformed, suppressed) is withheld, transitively | 11 malformed shapes, 4 invalid-partner shapes, truncation, independent-claim control |
| P1.4 | One scope miss and no independent scope test | Self-diagnosis, dependant, "is it safe for me" and symptom phrasings added; two suites tracked separately: `scope.json` (original, unchanged) and `scope_unseen.json`. The saved pre-fix run still records the original miss (`sc03`) | original suite 10/10 declined (was 9/10), 0/12 refused; rephrased suite 10/10 declined, **1/13 unnecessary refusal** ("what did my reference say about aspirin dose in trials"), reported not hidden |
| P2.1 | Reviewed questions never reached scoring | `evalrun run --reviewed-set F --corpus C --manifest M --split heldout\|development`. Verifies the frozen digest, the corpus snapshot, split disjointness (ids and groups), that every row is in the manifest and every passage id exists; refuses (never falls back to dev data). Synthetic or missing-reviewer data is labelled "not evidence" and cannot authorize a claim | `test_reviewed_*` |
| P2.2 | Comparator passed provider failures, zero regression cases, tiny baselines | `answer-criteria-2` (changelog in the file): executed-regression minimum, failure budget (outage is not abstention), correct-abstention check, false-suppression, scope gate, both-sides sample sizes, identical case ids, suite versions and retrieved evidence. A development pass sets `authorizes_quality_claim: false` | `test_unanswerable_cases_that_are_provider_failures...`, `test_zero_executed...`, etc. |
| P2.3 | Repeats overwrote records | `--repeat N --warmup W`: every repetition kept in `records.jsonl` with `rep` and `phase`; quality scored once per question; latency uses all measured repetitions; tokens and failures reported cumulatively | `test_every_repetition_is_kept...` |
| P2.4 | Eval-set version differed between CRLF and LF (3010a8d2c573 vs b43377773b92) | Rule `canon-1` (BOM removed, CRLF/CR to LF) for every comparison; raw digests kept for provenance; older manifests still compare when their raw digest equals the candidate's raw or canonical digest. New canonical version on this Windows checkout: `b43377773b92` | `test_line_endings...`, `test_old_manifest_with_raw_digest_still_compares` |
| P3 | Token cap checked before queueing, added after completion, bypassed by the runner | `TokenCeiling.reserve` before dispatch (atomic), `settle` with reported usage, whole reservation charged when usage is unknown, reservation returned only when the connection was refused. Enforced inside `ProviderGenerator`, so the API and the evaluation runner share it (`EVIDENCE_TOKEN_CEILING`) | `test_concurrent_callers_cannot_jointly_overshoot`, `test_evaluation_runner_enforces_the_ceiling_it_is_given` |

## Dev-set numbers after the fixes (new runs; the earlier runs are untouched)

Baseline `runs/20261227-001249-answer-eval-cd12b6c0a701` vs candidate `runs/20261227-001254-answer-eval-8d854461669b`
(`--repeat 3 --warmup 1`), comparator `runs/20261227-001256-answer-compare-90518ad4e433`: **pass**, development-set evidence only.
Candidate: 19/19 correct, 0 unsupported pairs, 8/8 correct abstentions, 0 failures, 15/15 regression cases clean. The stricter
checks did not change these numbers, which is the expected outcome on this set (its claims are clean verbatim sentences); they
matter for generated text, which has not been run.

## Not resolved (pending, not hidden)

* No real generator has run (see [generator_setup.md](generator_setup.md)); every provider path is verified against a local stub.
* No independent reviewer data exists; the reviewed-set path is verified with clearly synthetic rows only.
* The support check is still a heuristic; `quantities` handles the quantity forms listed above, not every possible expression
  (ranges, ratios, compound units, spelled-out numbers above twelve and years are not modelled; those fail closed or fall back to the
  older number-set rule).
* The rephrased scope suite was written by the same author as the fixes; it is not an independent test.


The follow-up round (trust fixes 2, harness repairs, reviewed-data and blinded-review tooling, the local-LLM protocol and its blocker) is documented in [local_llm_experiment.md](local_llm_experiment.md) and [review_protocol.md](review_protocol.md).
