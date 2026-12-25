# Decision record: which ranking pipeline for a 500 ms P95 budget

**Status:** accepted 2026-12-24 (BM25 default unchanged from the frozen 2026-12-23 decision). **Scope:** SciFact, one laptop (i5-11260H, CPU), validation evidence only.

## Options
| | what | val nDCG@10 | P95 ms (c=1) | memory |
|---|---|---|---|---|
| A | BM25 | 0.7084 | 13 | 0.3 GB |
| E | BM25 + fine-tuned MiniLM, RRF | 0.6553 | 38 | 0.6 GB |
| F | E + pretrained cross-encoder, top 20 | 0.6873 | 2,186 | 0.9 GB |
| G | E + fine-tuned cross-encoder, top 20 | 0.7090 | 2,389 | 0.9 GB |
Sources: [serving_benchmark.md](serving_benchmark.md) (3 x 60 s runs per level, one process per variant, F and G about 100 samples), run
`20261224-124343-serving-benchmark-*`; quality recomputed offline and equal to the historical validation values.

## Decision
Serve **A** by default. Offer E, F, G as named, visible alternatives (the UI compares them side by side). The 500 ms rule excludes F and G.
No variant beats A with intervals that exclude zero on both resampling schemes ([decision_check.md](decision_check.md)).

## What would justify a slower option
Evidence that G beats BM25 on fresh queries (the F-to-G gain is +0.022, query interval [+0.000, +0.045], group interval [-0.004, +0.049]),
or a latency fix: a 2.4 s P95 needs about a 5x cut. ONNX did not give it (2.3x slower here). A smaller or distilled reranker, fewer
candidates (top 10 halves the cost) or a GPU are the untested levers. Historical test results (G 0.7233 vs A 0.6708) pointed the same
way as a quality gain but at the same latency cost; the test set cannot be used to tune.

## Revisit when
the corpus, hardware or latency budget changes; a new labelled query set exists; a second seed is run; or E's validation regression
(-0.053 vs A, mostly ordering errors on rare-term queries) is addressed, for example by a fusion weight chosen on new data.

## One decision to reproduce yourself
Re-apply the selection rule from raw data: `servebench report --run runs/20261224-124343-serving-benchmark-219a80c173bc` and
`python -m evidence_search.decisions`, then explain why A wins although G's point estimate is higher.
