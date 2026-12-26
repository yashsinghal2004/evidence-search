# Ingestion benchmark: quora10k

10000 documents from `artifacts/ingest/_sources/quora_100000.jsonl`, encoder `all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41` (real-model), batch 64. index-only: Quora questions, real encoder, no relevance claim
Hardware: Intel64 Family 6 Model 141 Stepping 1, GenuineIntel, Windows-11-10.0.26300-SP0, device cpu, torch threads 6.

| Step | Docs | Elapsed s | Docs/s | Vectors recomputed | Vectors reused | Peak RSS MiB (process so far) |
|---|---|---|---|---|---|---|
| first build | 10000 | 66.6 | 150 | 10000 | 0 | 850 |
| identical rerun | 10000 | 3.2 | 3135 | 0 | 10000 | 850 |
| update with deletions (after interrupt + resume) | 10000 | 3.2 | 3171 | 150 | 4858 | 850 |

* Identical rerun: **0** new embedding calls, published a new version: False.
* Update: delta applied {'added': 100, 'edited': 100, 'deleted': 100}; matrix rebuild from cached vectors took 0.24 s (full rebuild, not incremental).
* Interrupted halfway: {'live_version_unchanged': True, 'live_results_unchanged': True}.
* After resume only 150 vectors were computed in total across the resumed run.
* Equivalence: {'ids_match_independent_parse': True, 'no_duplicate_ids': True, 'deleted_ids_absent': True, 'sampled_vectors_checked': 200, 'min_cosine_to_fresh_encoding': 0.9999998211860657}.
* Rollback: {'active_is_v1': True, 'results_equal_to_before_update': True}.
* Encoder-change invalidation: {'old_key': 'e48645fb32e9e235', 'new_key': '86f4220df75765c9', 'vectors_recomputed': 10000, 'n_docs': 10000, 'new_version_published_not_activated': True}.
* Disk: 36.0 MiB after the first build, 87.9 MiB after the update (two versions plus the vector store).

Which steps are incremental: embeddings (reused by content hash plus encoder key). Which are not: reading and validating the whole source, and assembling the matrix.
