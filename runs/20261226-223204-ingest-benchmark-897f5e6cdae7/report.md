# Ingestion benchmark: scifact

5183 documents from `artifacts/data/scifact/corpus.jsonl`, encoder `all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41` (real-model), batch 64. real abstracts, real encoder; ingestion timing only (no relevance claim)
Hardware: Intel64 Family 6 Model 141 Stepping 1, GenuineIntel, Windows-11-10.0.26300-SP0, device cpu, torch threads 6.

| Step | Docs | Elapsed s | Docs/s | Vectors recomputed | Vectors reused | Peak RSS MiB (process so far) |
|---|---|---|---|---|---|---|
| first build | 5183 | 186.0 | 28 | 5183 | 0 | 897 |
| identical rerun | 5183 | 1.7 | 3079 | 0 | 5183 | 897 |
| update with deletions (after interrupt + resume) | 5183 | 2.4 | 2162 | 78 | 2545 | 897 |

* Identical rerun: **0** new embedding calls, published a new version: False.
* Update: delta applied {'added': 52, 'edited': 52, 'deleted': 52}; matrix rebuild from cached vectors took 0.10 s (full rebuild, not incremental).
* Interrupted halfway: {'live_version_unchanged': True, 'live_results_unchanged': True}.
* After resume only 78 vectors were computed in total across the resumed run.
* Equivalence: {'ids_match_independent_parse': True, 'no_duplicate_ids': True, 'deleted_ids_absent': True, 'sampled_vectors_checked': 200, 'min_cosine_to_fresh_encoding': 0.9999997615814209}.
* Rollback: {'active_is_v1': True, 'results_equal_to_before_update': True}.
* Encoder-change invalidation: {'old_key': 'e48645fb32e9e235', 'new_key': '86f4220df75765c9', 'vectors_recomputed': 5183, 'n_docs': 5183, 'new_version_published_not_activated': True}.
* Disk: 18.7 MiB after the first build, 45.7 MiB after the update (two versions plus the vector store).

Which steps are incremental: embeddings (reused by content hash plus encoder key). Which are not: reading and validating the whole source, and assembling the matrix.
