# Caching decision

**Decision: leave all caches OFF by default.** They are implemented, bounded, switchable (`EVIDENCE_CACHE=1`) and tested, but the
measured benefit exists only for repeated queries, and how often users repeat a query is **unknown** (there is no usage log).
Turn the result cache on only if real traffic shows a repeat share high enough to matter.

## What exists

| Layer | Where | Key (SHA-256, no raw text) | Bound |
|---|---|---|---|
| Query embedding | `Searcher.embed_cache` | scope, exact query string | `EVIDENCE_CACHE_EMBED_SIZE` (1024), TTL `EVIDENCE_CACHE_TTL_S` (600 s), LRU |
| Retrieval result | `Searcher.result_cache` | scope, mode, top_k, exact query string | `EVIDENCE_CACHE_RESULT_SIZE` (1024), TTL, LRU |
| Prompt prefix | `ProviderGenerator.request_body` | n/a (provider side) | system prompt is first and constant; `cached_input_tokens` is recorded when the provider reports it |

`scope` = variant fingerprint + data version + model version. A different variant, weights, data version or top_k can never hit
another entry. Answers, claims and verifier output are **not** cached (no semantic or full-answer cache). A cached ranking only
supplies document ids: passages and citations are rebuilt from the live corpus for every request, so a deleted or edited document
cannot be cited from a stale entry (`tests/test_cache.py::test_api_cached_retrieval_still_passes_citation_checks_after_a_deletion`).

## Measurement (validation queries only, one variable at a time)

Closed loop, one request at a time, same request sequence and loaded models for every condition, about 50% repeats by
construction (an assumption, not an observation), **one run per condition**. Latency is the in-process `Searcher.search` time, not
HTTP.

**Variant E** (BM25 + fine-tuned dense, RRF), 200 requests, 101 unique: `runs/20261226-220316-cache-benchmark-53d25c07f7dc`

| Condition | P50 ms | P95 ms | first-seen P50 | repeat P50 | hits / eligible lookups | rank mismatches vs off |
|---|---|---|---|---|---|---|
| off | 14.39 | 19.39 | 14.73 | 14.24 | - | 0 |
| embedding only | 10.64 | 17.51 | 14.21 | 4.57 | 99/200 | 0 |
| result only | 10.14 | 18.26 | 14.39 | 0.20 | 99/200 | 0 |
| both | 9.31 | 18.09 | 14.68 | 0.20 | embedding 0/101, result 99/200 | 0 |

**Variant G** (E + fine-tuned cross-encoder), 60 requests, 33 unique: `runs/20261226-220405-cache-benchmark-0b52a36842d2`

| Condition | P50 ms | P95 ms | first-seen P50 | repeat P50 | hits / eligible lookups | rank mismatches vs off |
|---|---|---|---|---|---|---|
| off | 1703.39 | 1794.44 | 1702.03 | 1703.39 | - | 0 |
| embedding only | 1701.68 | 1809.39 | 1704.55 | 1700.95 | 27/60 | 0 |
| result only | 1386.10 | 1810.19 | 1698.57 | 0.23 | 27/60 | 0 |
| both | 1447.44 | 1849.67 | 1807.36 | 0.27 | embedding 0/33, result 27/60 | 0 |

## Reading it

* A result-cache hit costs about 0.2 ms; a miss costs the normal path. Every ranking was identical with caches on and off (0
  mismatches), so quality did not change; errors and timeouts were 0.
* **P95 did not improve** in either variant (E 19.4 to 18.3 ms is within the spread of a single run; G 1794 to 1810 ms). P95 is set by
  first-seen queries, which no cache helps. Only P50 and repeat latency fell.
* The embedding cache saves about 4 to 10 ms on E repeats and nothing measurable on G, where the reranker dominates (about 1.7 s).
  With the result cache on, the embedding layer sees only first-seen queries, so it shows 0 hits in "both".
* "both" is not clearly better than "result only" in either table; the differences between them are single-run noise.
* Memory: the process RSS deltas in the raw results are negative or tiny and are **not** a usable measurement (allocator noise on a
  loaded laptop). Arithmetic bound instead: an embedding entry is 384 floats = 1.5 KiB; 1,024 entries is about 1.5 MiB plus result
  entries of a few KiB each.
* Not measured: prompt caching (no provider; the adapter records `cached_input_tokens`, with `null` meaning "provider reports
  nothing", distinct from a measured 0), HTTP-level latency, concurrent load, more than one run per condition, real repeat rates, cost.

## When to revisit

Enable `EVIDENCE_CACHE=1` for the result layer if logs show a repeat share well above what would justify the extra state, and
re-run `python -m evidence_search.cachebench --variant E --n 200 --repeat-fraction <observed>` with several runs per condition.
Do not enable the embedding layer on G: no measurable gain.

Reproduce: `python -m evidence_search.cachebench --variant E --n 200 --repeat-fraction 0.5` (about 1 minute) and `--variant G --n 60` (about 5 minutes), CPU only.
