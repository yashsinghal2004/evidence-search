# Optional protocol: a second reranker training seed (not run)

**Status: not run.** It needs about the same CPU time as the original G fine-tune and your approval to spend it. Nothing here was executed
or measured; no result is claimed.

## What it would and would not tell you
- A second **training seed** measures sensitivity of G to training randomness. It cannot tell whether G generalises to new queries.
- A **fresh, independently judged query set** addresses generalisation. Do not invent labels, and do not treat bootstrap draws as extra
  training runs: the bootstrap resamples queries, not training.

## Fixed inputs (same as the original G)
Original split and validation queries; first-stage candidates fixed to E's saved top 100 from
`runs/20261223-101300-rerank-dev-6dce87e291ff/first_stage.json`; negatives mined by the base-MiniLM hybrid; base cross-encoder
`ms-marco-MiniLM-L6-v2` at the pinned revision; lr 1e-5, 1 epoch, batch size 8, depth 20. Only `--seed` changes.

## Commands (isolated output, nothing overwritten)
```powershell
python tasks.py train-reranker --preflight --seed 43 --run-id 20261227-train-reranker-G-seed43 --out artifacts/models/reranker-G-seed43
python tasks.py train-reranker --seed 43 --run-id 20261227-train-reranker-G-seed43 --out artifacts/models/reranker-G-seed43
```
`tasks.py train-reranker` already passes `--batch-size 8` (the module's own default is 16, so do not call the module directly).
The `--preflight` command above was run on 2026-12-26 and printed `preflight OK` (it resolves paths and validates candidates; it trains nothing).
Expected artifacts: `artifacts/models/reranker-G-seed43/` and `runs/20261227-train-reranker-G-seed43/` (config, metrics, rankings).

## Reading the result
Score the new run on validation only with the existing offline path, then add it to a copy of `configs/variants.scifact.json` under a new
name with its own sha256 pins; do not edit the existing G entry. Report the seed-to-seed spread of validation nDCG@10 next to the
F-to-G interval in `docs/decision_check.md`. If the spread is as large as the +0.0217 gain, that gain is within training noise.
