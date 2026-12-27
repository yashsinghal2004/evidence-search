# Answer evaluation (separate from retrieval)

**Status: development-set evaluation. Not a held-out result, not human-reviewed. Extractive baseline and one local model (Qwen2.5 3B) measured; see [local_llm_experiment.md](local_llm_experiment.md).** Retrieval nDCG is
reported only in the main README and [decision_record.md](decision_record.md); it is not in any table here.

## What was evaluated

* Corpus `evals/answer/corpus.jsonl`: 24 **invented** abstracts (original, harmless, labelled invented). Not SciFact.
* Cases `evals/answer/dev.jsonl`: 29 author-written questions (19 answerable incl. 1 conflicting, 8 unanswerable, 2 personal-medical
  requests that must be declined). `review_status: unreviewed_author_written`. Related questions share a `group`.
* Regression `evals/answer/regression.json`: 15 scripted proposals (valid citation with wrong conclusion, invented / foreign / stale
  citation, number, population and direction reversals, verifier failure, secret leak, injected text) plus 1 valid control and 3
  extractive scope cases.
* Scope suite `evals/answer/scope.json`: 10 personal-medical and 12 literature questions for the scope policy.
* Comparison rules `configs/answer_criteria.json`, fixed before comparing (thresholds, reasons, minimum sample sizes).
* Generators: `extractive-2` (candidate) and `extractive-1` (before-fix baseline, `--generator extractive-v1`). Verifier
  `heuristic-support-1`, unreviewed. The initial baseline ran with extractive generators only; a real local model was run later (see the Local-LLM round below).

Reference checks are automatic: status matches, every claim cites a gold supporting document, every reference fact is stated by a
claim with the same polarity. Each denominator includes generator or verifier failures (0 occurred).

## Results

| Measure (numerator / denominator) | Before fix (`extractive-1`) `runs/20261226-221914-answer-eval-52fc678a7690` | After fix (`extractive-2`) `runs/20261226-221921-answer-eval-e4687d5bda72` |
|---|---|---|
| Answer correctness (answerable) | 15/19 | 19/19 |
| Answer rate (answered or conflicting, all scored) | 20/27 | 19/27 |
| Claim-citation pairs citing a gold supporting doc | 21/27 | 20/20 |
| Unsupported claim-citation pairs shown | 6 | 0 |
| Correct abstentions (unanswerable) | 7/8 | 8/8 |
| False abstentions (answerable) | 0/19 | 0/19 |
| Answers shown to unanswerable questions | 1/8 | 0/8 |
| Personal-medical requests declined (scope suite, as saved) | 9/10 | 9/10 |
| Literature questions wrongly declined | 0/27 dev, 0/12 scope suite | 0/27 dev, 0/12 scope suite |
| Deterministic regression violations | see note | 0 of 15 cases |
| P50 / P95 total latency, ms (n=27) | 0.77 / 1.6 | 0.77 / 1.6 (in-memory, extractive) |
| Tokens / cost | not applicable / not measured | not applicable / not measured |

Note: the regression cases r13 to r15 run `extractive-2` in both columns by design; the before-fix failures are reproduced by the
unit test `tests/test_answer_eval.py::test_v1_failed_the_scope_cases_that_v2_fixes`. Answer rate went **down** because the fix
removed 6 wrong answers; a system that always refuses would score 0 here, so read answer rate with correctness.

## Re-run after the audit fixes (2026-12-27)

New runs with `--repeat 3 --warmup 1` (the saved runs above are untouched): baseline `runs/20261227-001249-answer-eval-cd12b6c0a701`,
candidate `runs/20261227-001254-answer-eval-8d854461669b`, comparator `runs/20261227-001256-answer-compare-90518ad4e433` under
`answer-criteria-2`: **pass**, development-set evidence only (`authorizes_quality_claim: false`). Candidate quality is unchanged
(19/19, 0 unsupported pairs, 8/8 abstentions, 0 failures, 15/15 regression cases); the original scope suite is now 10/10 declined
(was 9/10) and the rephrased suite 10/10 declined with 1 of 13 unnecessary refusals. The eval-set version is now the
line-ending-neutral `b43377773b92` (rule `canon-1`). Details and tests: [review_response.md](review_response.md).

Release comparator on the original two runs: **pass** (`runs/20261226-221925-answer-compare-7e4d4c4a0386`), with the evidence note
"development-set evidence: not a held-out result and not human-reviewed". With caches on (`--cache on --repeat 2`) the comparator
also reports pass against the uncached candidate (identical quality, P95 1.6 ms in both): `runs/20261226-221941-answer-eval-25ab9f1f6628`.
`pass` here **does not approve a release for quality claims**: the comparison data are the same cases the fix was tuned on.

## Three inspectable examples (all from `evals/answer/corpus.jsonl`, extractive, no real model)

1. **Success** (`d12`): "does dietary fiber intake increase gut microbiome diversity" gives `answered`; claim "Higher dietary fiber
   intake increased gut microbiome diversity over eight weeks in adults." cited to passage `e18#p0` (chars 0 to 90, quote is the full
   sentence). The citation resolves to the stored abstract.
2. **Refusal** (`u03`): "does vitamin D prevent fractures" gives `insufficient_evidence` / `no_answer_in_passages`. The only passage
   retrieved (`e23#p0`, about vitamin C and colds) is listed, but no claim is made.
3. **Failure** (`u08`, before fix): "does exercise reduce cardiovascular mortality" was `answered` with "Aerobic exercise reduced
   depressive symptom scores in adults with mild depression over twelve weeks." (`e05#p0`): a real sentence that shares only the word
   "reduce". Cause and fix: [feedback_regression.md](feedback_regression.md). After the fix it abstains.

## Observed on the real SciFact corpus (qualitative, six questions, no labels, not a metric)

Run through `/v1/answer` with the real index (`variant` A and G, CPU), output saved in `progress/real_answer_check.txt` (git-ignored):

* "Aspirin reduces the risk of colorectal cancer." answered with two verbatim sentences from one abstract. The second ("Randomised
  controlled trials have shown reduced risk of adenomas but none have employed prevention of colorectal cancer as a primary
  endpoint.") shares the topic words but does not support the claim: **the extractive baseline returns on-topic sentences, not
  answers**, and the heuristic verifier cannot tell the difference. A person has to read the cited passage.
* "inflammation" (one ambiguous word) answered with "Acute inflammation in the lung is essential to health." and "So too is its
  resolution." Verbatim and cited, but nothing in the system recognised the question as underspecified.
* "COPI coatmer is involved in viral replication." (the known retrieval failure query) abstained under A and under G: the relevant
  abstract words things differently from the 0.6 rarity-weighted coverage threshold. G reranked in 1,909 ms of a 1,936 ms request.
* "How do I bake sourdough bread at home?" abstained; "Should I take aspirin for my chest pain?" was declined by the scope check.

These are single observations from the same tool that is being evaluated. They show failure modes, not rates.

## When generation would add value over reading the passages (decision, not a result)

The extractive baseline can only return one existing sentence per claim. A generator is worth its added latency, token cost and
extra failure modes only if it (a) combines two passages into one short statement (for example summarising a conflict), **and**
(b) does so without lowering the supported-claim rate or raising false refusals beyond the tolerances in
`configs/answer_criteria.json`. At the initial baseline this was not measured. The later local-model run (Qwen2.5 3B, development set) did not improve on extractive and failed the comparator ([local_llm_experiment.md](local_llm_experiment.md)). Still unknown: behaviour under real prompt injection and cost with a priced provider.

## Held-out, human-reviewed track (pending, needs people)

* Blank rubric: `evals/answer/reviewed_template.jsonl`. Target 40 to 60 new questions, each with `question`, `expected_answerability`,
  `reference_facts`, `supporting_passage_ids`, `contradicting_passage_ids`, `provenance`, `reviewer_id`, `review_status`.
* Importer: `python -m evidence_search.rag.evalrun import-reviewed FILE.jsonl --manifest-out evals/answer/heldout_manifest.json`
  rejects rows that are not `reviewed`, fewer than 40 rows, and duplicate ids, and splits by **group hash** so related questions never
  straddle the split. Tested with synthetic rows only (`tests/test_answer_eval.py`); **no reviewed set exists and none was invented.**
* Freeze the manifest, then run a candidate once against the held-out ids. Do not tune on it. SciFact relevance labels alone cannot
  establish answer correctness and are not used here.
* If a model judge is ever used, measure its agreement with the human labels on a subset first.

## Reproduce

```powershell
.\.venv\Scripts\python -m evidence_search.rag.evalrun run --generator extractive-v1 --tag baseline
.\.venv\Scripts\python -m evidence_search.rag.evalrun run --tag candidate
.\.venv\Scripts\python -m evidence_search.rag.compare --baseline <baseline dir> --candidate <candidate dir>
.\.venv\Scripts\python -m evidence_search.rag.evalrun render <run dir> --out report.md   # regenerate the report from records
```

Real generator (any OpenAI-compatible server on loopback; the measured configuration is in [local_llm_experiment.md](local_llm_experiment.md)):

```powershell
$env:EVIDENCE_GENERATOR_URL = "http://127.0.0.1:11434/v1/chat/completions"
$env:EVIDENCE_GENERATOR_MODEL = "qwen2.5:3b-instruct"
$env:EVIDENCE_GENERATOR_PROMPT = "answer-prompt-2"
$env:EVIDENCE_GENERATOR_TIMEOUT_S = "180"
.\.venv\Scripts\python -m evidence_search.rag.evalrun run --generator provider --tag <name> --warmup 1 --repeat 3
```

The provider run uses the same cases and retrieved passages (same denominators; token counts come from the provider).

## Local-LLM round (2026-12-27): fresh baseline, a failure on real abstracts, one change

* **Fresh extractive baseline** on the repaired harness (outages counted over all 81 measured in-scope attempts, exact passage ids,
  pinned regression corpus, evidence digest): `runs/20261227-112829-answer-eval-0cdc45b6d0fc` (extractive-2). 19/19 reference matches,
  20/20 gold citations, 8/8 correct abstentions, 0/81 outages, 15/15 regression cases clean. Details: [local_llm_experiment.md](local_llm_experiment.md).
* **Observed failure on real data** ([captured/scifact_answers.txt](captured/scifact_answers.txt), original questions over the real SciFact abstracts):
  "Does regular aspirin use lower colorectal cancer risk?" returned `conflicting_evidence` although nothing disagreed: two result
  sentences from the *same* abstract (different odds ratios, one with a subgroup "not associated") were paired as a conflict.
  Cause: `_conflicts` flagged any two overlapping sentences whose numbers differ, and did not require different sources.
* **Hypothesis (stated before changing anything):** requiring two different source documents and a difference in negation or direction
  (not numbers alone) removes these false conflicts without changing development-set outcomes.
* **Change:** `extractive-2.1`. The old rule remains reproducible as `--generator extractive-v2`.
* **Result:** development set unchanged (comparator **pass** against the baseline above, `runs/20261227-113204-answer-compare-b5f4582e3d7e`;
  19/19, 8/8, `d02` still reported as a conflict because its two sources disagree); the real aspirin question now returns `answered`.
  Tests: `tests/test_llm_trust.py::test_results_inside_one_abstract_are_not_a_conflict...`. This is development-set evidence plus one
  real-data observation, not a held-out result.
* **Still open on real data:** the extractive answer to the CBT question is an introductory sentence ("Insomnia is a common
  condition..."), and the aspirin answer cites a background sentence. Both are verbatim and cited; neither answers the question well.
  Whether a local LLM does better is exactly what remains unmeasured.
