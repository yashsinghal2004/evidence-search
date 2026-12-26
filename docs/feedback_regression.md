# Learning from failures

Two mechanisms, both kept separate from labelling:

1. **Reviewed feedback to regression cases.** `POST /v1/feedback` (existing contract, consent required, no query text) writes
   `feedback/feedback.jsonl`. `python -m evidence_search.rag.feedback_review queue feedback/feedback.jsonl --out queue.jsonl`
   groups recurring (doc, label) observations (default: at least 3) into a queue marked `pending`.
   `... promote queue.jsonl --out cases.json` accepts only items a named reviewer set to `confirmed`. Raw feedback stays private
   (the `feedback/` directory is not committed). **No real feedback exists yet**, so the workflow is tested only with clearly
   synthetic input (`tests/test_feedback_review.py`); it is not evidence of usage.
2. **A defect found by the evaluation harness, fixed with before and after evidence.** Observed, not synthetic:

| Step | Detail |
|---|---|
| Observed failure | On the development set the first extractive generator (`extractive-1`) answered `does exercise reduce cardiovascular mortality` with a sentence about depression, and answered adults-only questions with sentences about children. Run `extractive-v1` reproduces it. |
| Cause | Coverage counted every question word equally, so generic words ("reduce", "symptoms", "adults") satisfied the 50% threshold without the topic word. A sentence about a different population was never excluded. |
| Fix | `extractive-2`: coverage weighted by term rarity over the corpus snapshot (threshold 0.6) and skip sentences that name a different population than the question. |
| Before (`extractive-v1`) | 15/19 correct, 6 unsupported claim-citation pairs, 1 of 8 unanswerable questions answered |
| After (`extractive-2`) | 19/19, 0 unsupported pairs, 0 of 8 answered. Related new cases: `r13`, `r14`, `r15` in `evals/answer/regression.json` |
| Caveat | The fix was found and tuned on the same 27 development cases, so the "after" numbers are optimistic. The held-out set is still pending. |
| Reproduce | `python -m evidence_search.rag.evalrun run --generator extractive-v1 --tag baseline` then `... run --tag candidate-v2` then `python -m evidence_search.rag.compare --baseline <dir> --candidate <dir>` |
