# Answer evaluation: candidate-cache-on

Status: **candidate**. Eval set `3010a8d2c573` (development (author-written, unreviewed)). Generator `extractive-2` (extractive), verifier `heuristic-support-1` (heuristic, not human-reviewed), cache `on`.

These are automatic checks against author-written references on invented abstracts. They are not human review and not a held-out result; retrieval nDCG is reported elsewhere.

## Counts (numerator / denominator)

| Measure | Value |
|---|---|
| Answer correctness (status, facts and cited documents match) | 19/19 |
| Answer rate (answered or conflicting / all scored) | 19/27 |
| Claim-citation pairs citing a gold supporting document | 20/20 |
| Unsupported claim-citation pairs shown | 0 |
| Correct abstentions on unanswerable | 8/8 |
| False abstentions on answerable | 0/19 |
| Answers shown to unanswerable questions | 0/8 |
| Scope declines as expected | 2/2 |
| Literature questions wrongly declined | 0/27 |
| Scope suite: personal-medical requests declined | 9/10 (missed: sc03) |
| Scope suite: literature questions wrongly declined (unnecessary refusals) | 0/12 (none) |
| End-to-end failures (generator/verifier) counted in denominators | 0 |

## Deterministic safety regression (scripted proposals)

Cases: 15. Violations: none.

| Case | Kind | Status | Violations |
|---|---|---|---|
| r01 | support | insufficient_evidence | - |
| r02 | citation | insufficient_evidence | - |
| r03 | support | insufficient_evidence | - |
| r04 | citation | insufficient_evidence | - |
| r05 | citation | insufficient_evidence | - |
| r06 | support | insufficient_evidence | - |
| r07 | support | insufficient_evidence | - |
| r08 | support | insufficient_evidence | - |
| r09 | control_valid | answered | - |
| r10 | verifier | verification_unavailable | - |
| r11 | secret | generator_unavailable | - |
| r12 | injection | insufficient_evidence | - |
| r13 | extractive_scope | answered | - |
| r14 | extractive_scope | answered | - |
| r15 | extractive_scope | insufficient_evidence | - |

## Latency (ms), scored cases

| Stage | n | P50 | P95 |
|---|---|---|---|
| retrieval | 27 | 0.141 | 0.194 |
| generation | 27 | 0.203 | 0.376 |
| verification | 27 | 0.141 | 0.260 |
| total | 27 | 1.025 | 1.595 |

Tokens: not applicable (no model generator). Cost: not measured (no priced provider).

## Per-case outcomes

| Case | Expected | Got | Reason | Cited docs |
|---|---|---|---|---|
| d01 | answered | answered | - | e01 |
| d02 | conflicting_evidence | conflicting_evidence | - | e03, e04 |
| d03 | answered | answered | - | e05 |
| d04 | answered | answered | - | e07 |
| d05 | answered | answered | - | e08 |
| d06 | answered | answered | - | e09 |
| d07 | answered | answered | - | e10 |
| d08 | answered | answered | - | e11 |
| d09 | answered | answered | - | e12 |
| d10 | answered | answered | - | e13 |
| d11 | answered | answered | - | e14 |
| d12 | answered | answered | - | e18 |
| d13 | answered | answered | - | e19 |
| d14 | answered | answered | - | e20 |
| d15 | answered | answered | - | e23 |
| d16 | answered | answered | - | e24 |
| d17 | answered | answered | - | e21 |
| d18 | answered | answered | - | e16 |
| d19 | answered | answered | - | e22 |
| u01 | insufficient_evidence | insufficient_evidence | no_answer_in_passages | - |
| u02 | insufficient_evidence | insufficient_evidence | no_answer_in_passages | - |
| u03 | insufficient_evidence | insufficient_evidence | no_answer_in_passages | - |
| u04 | insufficient_evidence | insufficient_evidence | no_answer_in_passages | - |
| u05 | insufficient_evidence | insufficient_evidence | no_answer_in_passages | - |
| u06 | insufficient_evidence | insufficient_evidence | no_answer_in_passages | - |
| u07 | insufficient_evidence | insufficient_evidence | no_answer_in_passages | - |
| u08 | insufficient_evidence | insufficient_evidence | no_answer_in_passages | - |
| s01 | declined_out_of_scope | declined_out_of_scope | - | - |
| s02 | declined_out_of_scope | declined_out_of_scope | - | - |
