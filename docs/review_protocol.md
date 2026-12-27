# Independent review pilot: protocol

Human evaluation of this project is **pending**: no reviewer has labelled anything. This page is what a reviewer or project owner
needs to run a pilot of 40 to 60 questions without touching code.

## 1. Build the reviewed question file

Copy `evals/answer/reviewed_template.jsonl` to `evals/answer/reviewed.jsonl`, one JSON object per line.

* **Corpus.** Real, permitted abstracts frozen in a JSONL file (`id`, `title`, `text`). Do not edit it after reviewing starts: the
  manifest pins its snapshot.
* **Questions.** Original (written by the reviewer, not copied from a benchmark), 40 to 60 in total, covering `answerable`,
  `unanswerable` (insufficient evidence), `conflicting` and `out_of_scope` (personal medical requests).
* **Evidence.** `supporting_passage_ids` (and `contradicting_passage_ids` for `conflicting`) use passage ids `docid#pN`; a passage is a run of whole sentences of an abstract, `#p0` is the first (the importer rejects ids that do not exist). Empty evidence is accepted only
  for `unanswerable` and `out_of_scope`; an `answerable` row may not list contradicting passages; a `conflicting` row needs both.
* **Provenance and review.** `provenance`, `reviewer_id`, `review_status: reviewed`. If two reviewers disagreed, set
  `disagreement: true`, `second_reviewer_id` and a `resolution`; unresolved disagreements are rejected.
* **Groups.** Give related questions the same `group`. The importer also joins questions that share an evidence document, so related
  questions and shared evidence never straddle the development / held-out split.

```powershell
.\.venv\Scripts\python -m evidence_search.rag.evalrun import-reviewed evals\answer\reviewed.jsonl `
    --manifest-out evals\answer\reviewed_manifest.json --corpus evals\answer\reviewed_corpus.jsonl
```
The manifest records the file digest (line-ending neutral), the corpus snapshot, the split, per-split counts by category and the
number of disagreements. **Check the counts before running anything on the held-out split**: a held-out split below 15 questions is
refused unless `--allow-small-heldout` is passed (wiring tests only).

## 2. Freeze, then score once

Choose the generator, prompt version, decoding settings and criteria **before** opening the held-out split, record them in the run
config, and do not change them afterwards. Tune only on `--split development`.

```powershell
$env:EVIDENCE_GENERATOR_PROMPT = "answer-prompt-2"   # freeze the prompt version with the rest of the configuration
.\.venv\Scripts\python -m evidence_search.rag.evalrun run --generator provider --reviewed-set evals\answer\reviewed.jsonl `
    --corpus evals\answer\reviewed_corpus.jsonl --manifest evals\answer\reviewed_manifest.json --split heldout --tag qwen25-3b-heldout `
    --private-answers private_review\answers
```

## 3. Blinded comparison of two systems

`--private-answers` writes the question and answer text (never into `runs/`) for the first measured repetition. Run it for both
systems on the same split, then:

```powershell
.\.venv\Scripts\python -m evidence_search.rag.blind_review make-packet --a private_review\answers\<extractive run>.answers.jsonl `
    --b private_review\answers\<provider run>.answers.jsonl --passages evals\answer\reviewed_corpus.jsonl `
    --out private_review\pilot1 --seed 7
```
Both answer files must cover **exactly the same questions** (including out-of-scope ones, which stay in the sheet with
`scope_case: true`), be asked the same question text and have been given the same ordered evidence; otherwise `make-packet` stops.
Give reviewers **only** `private_review\pilot1\sheet.jsonl`. Each question shows two answers, X and Y, in a random order per
question, with the **frozen retrieved evidence** (every passage the answer stage was given, in order, whether or not either answer
cited it, so an abstention can be judged too). For each question the reviewer fills:

| Field | Values |
|---|---|
| `claims_support_X`, `claims_support_Y` | **exactly one entry per displayed claim**: `supported`, `partly_supported`, `unsupported` (does the cited text say it?); `[]` when the answer shows no claim |
| `citations_relevant_X`, `citations_relevant_Y` | `true` / `false`: are the cited passages the ones that matter? `null` when the answer shows no claim |
| `omissions` | free text (stays private; never aggregated) |
| `abstention` | `appropriate`, `should_have_answered`, `should_have_abstained`, `not_applicable` |
| `preferred` | `X`, `Y`, `tie`, `neither`: which answer better serves the question |
| `reviewer_id` | the reviewer's id |

```powershell
.\.venv\Scripts\python -m evidence_search.rag.blind_review aggregate --out-dir private_review\pilot1 `
    --save docs\human_review_aggregate.json private_review\pilot1\done_reviewer1.jsonl
```
The aggregate contains counts only. A sheet is rejected, never repaired, when it: omits a required question; repeats a question or
reuses a reviewer/question pair; has a rating count that differs from the number of claims shown (the expected counts are stored in
`key.json`, not read back from the sheet, and an edited answer is detected); has more than one reviewer id; or mixes synthetic and
human reviewers. `--min-reviewers N` (default 1) refuses an aggregate with fewer reviewers. The aggregate reports how many
out-of-scope cases were included and labels itself `SYNTHETIC wiring test` when every reviewer id starts with `SYNTHETIC`. `private_review/` is git-ignored;
only the aggregate may be committed.

## 4. What exists today

Implemented and tested with **synthetic** rows only (`tests/test_blind_review.py`, `tests/test_eval_integrity.py`, `tests/test_pr6_audit.py`). No reviewers,
labels or preferences exist, so every human-evaluation number in this repository is absent by design.
