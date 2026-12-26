# Ingestion benchmark: quora100k

100000 documents from `artifacts/ingest/_sources/quora_100000.jsonl`, encoder `all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41` (real-model), batch 128. index-only: Quora questions, real encoder, no relevance claim
Hardware: Intel64 Family 6 Model 141 Stepping 1, GenuineIntel, Windows-11-10.0.26300-SP0, device cpu, torch threads 6.

| Step | Docs | Elapsed s | Docs/s | Vectors recomputed | Vectors reused | Peak RSS MiB (process so far) |
|---|---|---|---|---|---|---|
| first build | 100000 | 706.4 | 142 | 99960 | 40 | 1220 |
| identical rerun | 100000 | 16.1 | 6206 | 0 | 100000 | 1220 |
| update with deletions (after interrupt + resume) | 100000 | 21.3 | 4685 | 1494 | 48458 | 1220 |

* Identical rerun: **0** new embedding calls, published a new version: False.
* Update: delta applied {'added': 1000, 'edited': 1000, 'deleted': 1000}; matrix rebuild from cached vectors took 2.21 s (full rebuild, not incremental).
* Interrupted halfway: {'live_version_unchanged': True, 'live_results_unchanged': True}.
* After resume only 1494 vectors were computed in total across the resumed run.
* Equivalence: {'ids_match_independent_parse': True, 'no_duplicate_ids': True, 'deleted_ids_absent': True, 'sampled_vectors_checked': 200, 'min_cosine_to_fresh_encoding': 0.9999997615814209}.
* Rollback: {'active_is_v1': True, 'results_equal_to_before_update': True}.
* Disk: 360.2 MiB after the first build, 519.0 MiB after the update (two versions plus the vector store).

Which steps are incremental: embeddings (reused by content hash plus encoder key). Which are not: reading and validating the whole source, and assembling the matrix.
