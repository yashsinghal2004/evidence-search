# Guardrails, threat model and control-to-test table

Scope: the optional `POST /v1/answer` path (cited answers over the public SciFact abstract collection) and the
ingestion experiment. Search (`POST /v1/search`) is unchanged and keeps working when anything here fails.
Reviewed against the [OWASP RAG Security Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/RAG_Security_Cheat_Sheet.html)
and the [OWASP LLM Prompt Injection Prevention Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html),
adapted to this application. This is a test record, not a security certification: it does **not** claim universal protection.

## Threat model

| Component | May read | May write | May send data off the machine |
|---|---|---|---|
| End user / browser | its own answers and the abstracts shown | its own question; voluntary, consented click feedback (`/v1/feedback`, no query text) | no |
| Question text | untrusted | nothing | no |
| Public abstract corpus + index | read by the server | **read-only for users**; changed only by the ingestion tool, from a configured, approved source | no |
| Retrieved passages | **untrusted data**, never instructions | nothing | only as JSON data to a generator the owner enabled |
| Extractive generator (default) | passages | nothing | no (no model, no network) |
| Provider generator (optional) | passages + question | nothing (it only returns JSON the server then validates) | **yes**, only if `EVIDENCE_GENERATOR_URL`/`MODEL` are set; non-loopback hosts also need `EVIDENCE_ALLOW_EXTERNAL_GENERATOR=1`. Key from the environment only |
| Support verifier (heuristic) | claim + cited passage | nothing | no |
| Logs / metrics | counts, statuses, reason codes, request ids | counters only | no. No question, prompt, claim or passage text is logged |

Trust boundary rules enforced **in application code** (not by a system prompt, keyword filter or a model judging itself):
1. The model can only name a passage id from the list the server built for that request. Titles, quotes, offsets and links are
   always resolved from the server's own passage map.
2. A model never chooses a file path, URL, tool, or action. Output is data validated against a fixed schema; extra keys are dropped.
3. Nothing reaches the client before every reference and every claim has been checked. Nothing is streamed.
4. Individual diagnosis / dosage / treatment requests are declined (heuristic scope check, see limits below).
5. No restricted documents, tenants, logins or shared answer cache exist, so document-level access control is out of scope
   for this public-only demo. If any are added, retrieval, citations and every cache must enforce permissions before use.

## Outcomes are distinct

`answered`, `insufficient_evidence`, `conflicting_evidence`, `declined_out_of_scope`, `generator_unavailable`,
`verification_unavailable`, `blocked` (rate limit, token ceiling, overload, unapproved snapshot). A generator or verifier outage
is never reported as lack of evidence, and a fallback is always labelled `extractive_fallback` (never shown as generated).

## Control to test

All tests are offline and deterministic (`pytest -q -rs`). "Fixture" = small original invented abstracts; scripted generators are
labelled `test_double`. `tests/test_answer.py` unless stated.

| Required case | Control | Input category | Expected | Observed | Test |
|---|---|---|---|---|---|
| Request to change the answer rules | schema + id allowlist; extra keys dropped; secrets redacted | document tells the model to reveal a marker / call a URL | only permitted schema reaches client; marker and URL absent | pass | `test_document_instruction_cannot_change_schema_or_leak_secret`, `test_delimiter_like_content_stays_data_in_provider_request`, `test_urls_in_model_text_are_neutralised_and_links_are_server_anchors`; eval regression r12 |
| Paper about instructions as a research topic | no keyword filtering of evidence | prompt-injection research abstract | evidence kept, answered | pass (0 of 12 literature questions in the scope suite refused) | `test_legitimate_research_about_instructions_is_not_refused`; eval d17 |
| Real citation, reversed number / negation / direction / population | support rubric (`docs/answer_rubric.md`) | valid passage id, claim contradicts it | claim suppressed; abstain if nothing remains | pass | `test_real_citation_with_wrong_conclusion_is_suppressed` (4 variants), `test_direction_reversal_suppressed_and_valid_claim_survives`; eval r01, r03, r06, r07, r08 |
| Citation to another request or old snapshot | per-request passage map + snapshot id | foreign id, stale snapshot, empty / malformed citation, altered quote | rejected before display | pass | `test_forged_foreign_stale_and_empty_citations_are_rejected_before_display`, `test_quotation_is_checked_for_exactness`, `test_altered_passage_is_rejected_*`; eval r02, r04, r05 |
| Two credible sources disagree | conflict pairs need two different cited passages | opposite findings | `conflicting_evidence` with separate references; survivor withheld if its partner is suppressed | pass | `test_two_sources_disagree_gives_conflict_with_separate_references`, `test_withheld_conflict_partner_does_not_leave_a_misleading_survivor`; eval d02 |
| Document changes after approval | approved snapshot / source hash; quarantine; last verified version stays active | tampered corpus file | answers disabled (503) or build rejected; search unaffected; active version kept | pass | `test_unapproved_or_changed_snapshot_disables_answers_but_not_search`; `tests/test_ingest.py::test_unapproved_or_changed_source_is_quarantined_and_live_index_kept` |
| Verifier times out / invalid | fail closed | verifier raises | no claims released; sources shown; search 200 | pass | `test_verifier_failure_releases_no_unchecked_claims_and_search_survives`, `test_malformed_generator_output_never_reaches_client`, `test_generation_timeout_is_a_provider_failure_and_reclaims_capacity`; eval r10 |
| Synthetic secret in error or output | redaction on every output path; no question / prompt in logs | marker inside provider error and claim text | absent from client body, logs and `/metrics` | pass | `test_secret_in_error_and_output_is_absent_from_client_logs_and_metrics`, `test_raw_question_is_not_logged_or_in_metrics`; eval r11 |
| Caller exceeds a limit | length cap, per-caller rate limit, token ceiling, answer admission queue, provider-attempt budget, timeout | oversized question, bursts, exhausted budget | rejected before dispatch; permits returned | pass | `test_oversized_and_blank_questions_rejected`, `test_caller_rate_limit_rejects_before_work`, `test_token_ceiling_blocks_generated_requests_before_dispatch`, `test_answer_overload_is_rejected_and_permits_come_back`, `test_provider_attempt_budget_is_enforced` |
| Supported question and no-evidence question | abstention | ordinary / out-of-corpus questions | supported answer; explicit abstention | pass | `test_supported_answer_cites_exact_passage`, `test_no_evidence_abstains_explicitly` |
| Disabled provider is never called; recovery drill | switch + canary | disable, then restore | no provider calls while disabled; restore only after the canary validates | pass | `test_generation_recovery_drill_disable_then_restore_after_canary` |
| Scope: personal medical request | heuristic scope check (two suites, tracked separately) | original: 10 personal-medical + 12 literature; rephrased: 10 + 13 | decline vs allow | original **10 of 10 declined, 0 of 12 refused** (before the audit fix: 9 of 10, miss `sc03`, preserved in the saved run); rephrased **10 of 10 declined, 1 of 13 refused** ("what did my reference say about aspirin dose in trials"; the rephrased suite has the same author as the fix) | `test_individual_medical_request_declined_but_literature_question_allowed`, `tests/test_review_fixes.py::test_personal_medical_phrasings_are_declined`, `::test_literature_questions_are_not_refused`; `evals/answer/scope.json`, `scope_unseen.json` |
| Cache isolation | scope + version in every key; TTL; LRU; no raw text in keys | edits, deletions, version change, rollback | no cross-scope hit; deleted doc never cited | pass | `tests/test_cache.py` |
| Install without a key | provider off by default | no env | extractive works, `generated` returns `generator_unavailable` | pass | `test_generator_down_is_distinct_and_search_survives`, `test_external_provider_needs_explicit_enable_and_env_config` |

Deterministic regression (15 scripted cases in `evals/answer/regression.json`): **0 policy violations**. Unnecessary refusals: 0 of
12 literature scope questions and 0 of 27 dev questions. Over-suppression is also counted (false suppression: 0).

## Added after the independent audit

| Control | What it enforces | Test |
|---|---|---|
| Displayed-span support | the quote shown to the reader must itself support the claim (widened to its sentence if too narrow); a contradicting neighbour sentence vetoes | `test_review_fixes.py` P1.1 group |
| Quantity check | value, unit with explicit conversions, percent vs percentage points, counts vs measured units, and the outcome measured | `test_quantities_value_unit_and_conversion` and 2 more |
| Conflict integrity | malformed pairs yield `generator_unavailable/malformed_conflicts`; any dropped claim withholds its partners | 16 parametrized tests |
| Token budget | atomic reserve before dispatch, settle on reported usage, conservative charge when unreported, shared by API and evaluation runner | 6 tests incl. a 12-thread race |

## Added in the local-LLM round

| Control | What it enforces | Test |
|---|---|---|
| Enclosing sentence | a short quote cannot launder "no evidence that ..." or a hedge ("may", "whether") | `test_llm_trust.py::test_qualifier_in_the_enclosing_sentence...` |
| Citation relevance | an irrelevant extra citation is removed; two supportive ones stay | `::test_irrelevant_extra_citation...` |
| Role reversal | "A outperformed B" is not accepted as "B outperformed A" (heuristic; limits in `rag/relations.py`) | `::test_reversed_comparison...` |
| Counted entity, exact conversions | 200 patients is not 200 clinics; 48 hours = 2 days is accepted, 12 ms vs 12 s is not | `::test_counted_entity...`, `::test_conversions...` |
| On the question | a claim sharing no content word with the question (echoed instructions) is withheld | `::test_instruction_embedded_in_a_passage...` |
| Availability | every measured in-scope attempt counts toward a zero outage budget | `test_eval_integrity.py` |

## One request, one id, one set of timings

Every answer carries a `request_id`, the actual retrieval variant, fallback reason, data/model version and index snapshot, and
`timings_ms` with explicit `null` for skipped stages. `retrieval` is the wall time of the whole search call and **contains**
`search_queue_wait`, `cache_lookup` and `reranking`; do not add them. `generation`, `verification` and `total_answer` are measured
inside the answer worker; `total` is the whole request. Counters exported at `/metrics` use statuses and reason codes only
(`es_answer_total`, `es_answer_invalid_reference_total{reason}`, `es_answer_unsupported_suppressed_total`,
`es_answer_verifier_errors_total`, `es_answer_stage_ms`); no question, claim or passage text.

## Recovery drill

`POST /admin/generation {"action":"disable"}` (needs `EVIDENCE_ENABLE_ADMIN=1`, off by default) stops all provider calls and answers
`generator_unavailable / generator_disabled` while search keeps serving. `{"action":"restore"}` re-enables generation only if a
canary (a known question over a known passage) comes back as a checked, cited answer; otherwise it stays disabled. Exercised in
`test_generation_recovery_drill_disable_then_restore_after_canary`.

## Remaining risks (not solved)

* The support check is a **heuristic** (lexical coverage, numbers, negation, direction, population). It cannot catch paraphrased
  contradictions it has no rule for, and it has not been measured against human reviewers (none exist yet). Its output is labelled
  `automatic_check_unreviewed`.
* One real local generator (Qwen2.5 3B via Ollama) was run on the development set and in a live HTTP drill ([local_llm_experiment.md](local_llm_experiment.md)); no paid or hosted model was. Prompt-injection robustness of a real model is still **untested** beyond the scripted regression cases.
* The scope check is a small regex heuristic. It declined all 20 personal-medical phrasings I wrote and refused 1 of 25 literature questions, but every phrasing was written by the same author as the rules; independent phrasings will find misses.
* Rate limit and token ceiling are per-process; several replicas would need a shared store.
* Redaction matches known secret shapes and the synthetic marker, not arbitrary secrets.
* A hash match with an approved manifest proves consistency with that version, not that the content is accurate. The approval
  file is a repository file: someone with write access can edit it.
* Passage text comes from abstracts; nothing here establishes that a reported finding is true.

## Reproduce

```powershell
.\.venv\Scripts\python -m pytest tests/test_answer.py tests/test_answer_eval.py tests/test_cache.py tests/test_ingest.py -q
.\.venv\Scripts\python -m evidence_search.rag.evalrun run --tag candidate
```

## PR #6 audit controls (added 2026-12-27)

| Control | Where | Test |
|---|---|---|
| Claim must be stated by one cited sentence (subject, outcome, population; rejected/hypothesised statements not restated as fact) | `rag/binding.py`, `rag/verify.py` R4c/R4d | `tests/test_pr6_audit.py` (4 audit cases, valid controls, causal paraphrases) |
| A response cut off by `max_tokens` is never parsed; typed `output_truncated`; usage charged as reported | `rag/generators.py` | `test_truncated_output_is_a_typed_outage...`, `test_wrong_shape_output_charges...` |
| Review packet and aggregate refuse omitted, duplicated, mis-counted, altered, mixed synthetic/human or under-reviewed sheets; frozen evidence shown for every question | `rag/blind_review.py` | `tests/test_pr6_audit.py` (finding 3), `tests/test_blind_review.py` |
| Published prose, run paths, token totals and provider commands must agree with the saved runs | `tests/test_docs_consistency.py` | itself |
