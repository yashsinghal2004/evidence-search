# Experiment plan (frozen before any training — 2026-12-21)

Question: when is neural retrieval/reranking worth its latency and compute versus BM25?

## Candidate systems
| id | system |
|----|--------|
| A  | BM25 (k1=1.2, b=0.75, title+abstract) |
| B  | `sentence-transformers/all-MiniLM-L6-v2`, exact inner product |
| C  | RRF(A top-100, B top-100), k=60 |
| D0 | B fine-tuned: positive pairs + in-batch negatives |
| D1 | B fine-tuned: D0 + one mined hard negative per positive (BM25/B ranks 5-50) |
| E  | RRF(A, better of D0/D1 by validation), same RRF settings as C |
| F  | cross-encoder `cross-encoder/ms-marco-MiniLM-L6-v2` over the first stage (C or E), depth in {10, 20, 50} |
| G  | F fine-tuned on training positives + mined negatives (pending; may be skipped for compute) |
| F-ONNX-FP32 / F-ONNX-INT8 | optimised F |

## Protocol
- Data: `beir/scifact` train (809 q) split 85/15 with seed 42 into train/validation, grouped by
  identical normalised text and shared positive paper. Official test (300 q) is touched only by the
  final evaluator after the selection manifest is frozen. Supervised in-domain; not zero-shot.
- Metrics: nDCG@10 (primary), Recall@10, MRR@10, first-stage Recall@100. All judged queries in the
  denominator; unjudged docs count as non-relevant.
- Search depth: first stage 100 candidates per retriever; rerank depth chosen from {10,20,50} on validation.
- Selection rule (validation only): among eligible systems pick the **fastest within 0.01 absolute
  nDCG@10 of the best eligible one**. Eligible = warm P95 < 500 ms at concurrency 1 on the demo
  machine (CPU, bounded threads) and < 1% request failures. If none qualifies, report the miss and
  the measured trade-off. BM25 stays available as a fast mode regardless.
- Checkpoints: chosen by validation nDCG@10; the pretrained baseline wins if it is better.
- Variability: two extra seeds for the main comparison if compute allows, reported separately.
- Final: one controlled pass on the 300 test queries for the frozen variants; paired nDCG@10
  difference vs BM25 with a seeded query-bootstrap 95% CI (10,000 resamples).

## Hardware / budget
Local only: i5-11260H, 15.7 GB RAM, GTX 1650 4 GB, no paid compute. These targets are design goals, not results.
