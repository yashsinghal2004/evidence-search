# Dated clarifications to the historical reports

The historical documents (`docs/report.md`, `docs/analysis.md`, the frozen
`artifacts/serving/selection_manifest.json` and run `runs/20261223-141650-final-eval-89499e7eaef6`) are kept as written. Their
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

## 2026-12-26

7. **Interval display.** `docs/decision_check.md` printed the F-to-G query interval as `[+0.000, +0.045]` because endpoints were rounded to
   three decimals; the true lower bound is +0.000454. Endpoints now print with at least five decimals (scientific notation below 1e-4),
   verdicts are computed from unrounded values, and the report is re-rendered from the saved
   `runs/20261224-160344-decision-check-4e44b146f98a/result.json` (`python -m evidence_search.decisions --render ... --out <temp>`).
   The numbers did not change.
8. **Wording withdrawn.** "Statistically indistinguishable" (README, earlier draft) overstated the result. F to G cleared only the query
   interval; A to G (+0.0006) spans zero in both. No reliable advantage was established on this validation split, which is not evidence of
   equivalence.
9. **Units.** Sizes and RSS values derived from `2**20` bytes are now labelled MiB (the FAISS flat index is 153,600,045 bytes = 146 MiB,
   previously printed as "146 MB"). JSON fields named `*_mb` in saved runs hold MiB and are not edited.
10. **Failure-case wording.** Query 211's ranks (BM25 1, E 17, F 2, G 1) are observed from saved runs. The explanation for E's drop is a
    hypothesis that was not tested.
11. **CI.** The default-branch run [51748843828](https://github.com/yashsinghal2004/evidence-search/actions/runs/51748843828) belongs to
    revision `7361209`. The README now shows a live workflow badge instead of naming a stale run.

## 2026-12-27

12. **Commit IDs.** The git history was rewritten to remove personal notes. Commit IDs quoted in these documents and recorded in saved
    runs (`ce5f58e`, `7361209` and the `git_revision` fields in `runs/*/environment.json`) are the pre-rewrite IDs and no longer
    resolve in this repository; the saved runs themselves are unchanged. The GitHub Actions runs cited above belong to those pre-rewrite
    commits.
