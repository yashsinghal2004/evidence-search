# Dated clarifications to the historical reports

The historical documents (`docs/report.md`, `docs/analysis.md`, `STATUS.md`, the frozen
`artifacts/serving/selection_manifest.json` and run `runs/20261223-141650-final-eval-*`) are kept as written. Their
numbers were re-derived from the saved per-query scores and match (`docs/finish_audit.md`). The points below correct
wording that the evidence does not support.

## 2026-12-24

1. **Latency of the fine-tuned reranker G was never measured over HTTP in the original decision.** The historical
   2,018 ms P95 (concurrency 1) belongs to F, the *pretrained* cross-encoder reranking the top 20 of E. Statements such as
   "every reranker missed the 500 ms budget" are supported for F only. G has the same architecture and input sizes, so a
   similar cost is plausible, but until its own benchmark exists its latency is "unmeasured". The new, separate
   benchmark is [serving_benchmark.md](serving_benchmark.md).
2. **G was not excluded by the frozen rule.** On validation G scored 0.7090 against BM25's 0.7084 (a 0.0006 difference,
   far inside the 0.01 tolerance) and it had no HTTP measurement when the decision was frozen. The frozen decision
   (BM25) is unchanged; it is the historical auto choice and it is not revised by anything measured later.
3. **ONNX INT8 size reduction** (4x smaller, 23 MB) was measured for the *pretrained* cross-encoder only. It says nothing
   about G until G is exported and measured separately (see serving_benchmark.md, ONNX section).
4. **Three kinds of numbers must not be mixed:** historical *test* quality (300 official queries, scored once);
   *validation* quality (121 held-out training queries, used for all selection); and *serving latency* (measured on one
   laptop with the load generator on the same host). No claim here concerns production traffic or users.
5. **CI.** The only GitHub Actions run known at this time,
   [run 51300566034](https://github.com/yashsinghal2004/evidence-search/actions/runs/51300566034), is `success` for revision
   `ce5f58e` and says nothing about later changes.
6. **Defects found by an independent audit of `ce5f58e` and fixed afterwards** (details and regression tests in
   `docs/finish_audit.md`): permit double-release under repeated worker errors (`es_inflight` reached -4 in a reproduction),
   `tasks.py train-reranker` omitting the required `--first-stage`, UI compare requesting BM25 vs `auto` (which equals BM25),
   wheel without the UI, Docker reporting `fixture_demo=false` on the fixture corpus, hardcoded `epoch1` and Windows paths.
