# Incremental ingestion and recovery experiment

A separate namespace (`artifacts/ingest/<name>/`, git-ignored) with its own corpus manifest. It does not touch the retrieval indexes
under `artifacts/index/`, the frozen selection, or the historical 100,000-question FAISS study (which measured **index speed only**
and keeps that scope). Code: `src/evidence_search/ingest.py`; driver: `src/evidence_search/ingestbench.py`; tests:
`tests/test_ingest.py` (12, offline, synthetic hash encoder).

## What it does

* **Only configured, approved sources.** `python -m evidence_search.ingest build --source NAME` accepts names from
  `configs/ingest_sources.json`, never paths. A build is refused (and the source recorded under `quarantined_sources/`) unless its
  SHA-256 equals the one in the separately edited `configs/ingest_approved.json`. A matching hash proves consistency with the approved
  copy, not that the content is accurate; the approval file is a repository file and someone with write access can edit it.
* **Bounded batches.** The source is read line by line; only `(id, content hash)` per accepted document is kept in memory, not the
  texts. Malformed JSON, bad ids, empty or oversized text and conflicting duplicate ids go to `quarantine/` (reason and a hash of the
  line, not the raw row); identical duplicates are dropped.
* **Embedding reuse.** Vectors are keyed by content hash plus an encoder key (revision + preprocessing). Same text and same encoder:
  never re-embedded. A different revision or preprocessing creates a new key and everything is recomputed.
* **Incremental vs not.** Incremental: embedding. Not incremental: reading and validating the whole source, and assembling the
  matrix (a full rebuild from cached vectors, published as a new immutable version).
* **Checkpoints and resume.** Each batch commits vectors, appends to `docs.jsonl`, and writes `checkpoint.json` atomically.
  A resumed build skips committed source bytes and does not re-embed them.
* **Validate, then publish.** Before a version is written: unique ids, vector and id counts equal, finite values, encoder pin
  unchanged, and a retrieval smoke (20 sampled documents must retrieve themselves at rank 1). The version directory is renamed into
  place; `active.json` switches atomically and records the previous version.
* **Rollback and pinning.** `rollback` verifies the previous version's vector and id hashes **before** switching. An `ActiveIndex`
  handle is immutable and pinned to one version, so an in-flight answer keeps one generation.
* A failed build, validation failure or unapproved source never changes `active.json`.

## Measured (local CPU, one run per dataset, MiniLM-L6-v2 pinned revision, batch 64 / 128)

Hardware: Intel64 Family 6 Model 141 (i5-11260H class), Windows 11, 6 torch threads, no GPU. Peak RSS is the process peak working
set (it covers everything the process had done so far, so read it as an upper bound for that step).

| Dataset (label) | Docs | First build | Docs/s | Identical rerun | New embedding calls | Update (edit/add/delete 1% each, after an interrupt + resume) | Vectors computed in the resumed run (changed docs in total) | Matrix rebuild | Disk after update | Peak RSS |
|---|---|---|---|---|---|---|---|---|---|---|
| SciFact abstracts (real text, timing only) `runs/20261226-223204-ingest-benchmark-897f5e6cdae7` | 5,183 | 186 s | 28 | 1.7 s | **0** | 2.4 s | 78 (104) | 0.10 s | 45.7 MiB | 897 MiB |
| Quora questions, first 10,000 (**index-only**) `runs/20261226-223702-ingest-benchmark-8375272fa228` | 10,000 | 66.6 s | 150 | 3.2 s | **0** | 3.2 s | 150 (200) | 0.24 s | 87.9 MiB | 850 MiB |
| Quora questions, first 100,000 (**index-only**) `runs/20261226-223934-ingest-benchmark-cecd7f33fed0` | 100,000 | 706 s (11.8 min) | 142 | 16.1 s | **0** | 21.3 s | 1,494 (2,000) | 2.2 s | 519 MiB | 1,220 MiB |

Notes: Quora questions are short, so docs/s is not comparable with abstracts. The first Quora build reused 40 vectors because 40
documents share identical text with another id. In the update rows, the build was interrupted halfway; the remaining changed documents (26, 50 and 506 by
arithmetic: edits plus additions minus the resumed run's count) were embedded and committed before the interrupt and were not
recomputed on resume. The report lists only the resumed run's own counters. All three runs also showed:

| Check | Result (all three datasets) |
|---|---|
| Interrupted build leaves live version and live search results unchanged | yes / yes |
| Final ids equal an independent parse of the source; no duplicates; deleted ids absent | yes |
| 200 sampled vectors equal a fresh encoding (min cosine) | 0.9999997 to 0.9999998 |
| Rollback restores the earlier version and identical results | yes |
| Encoder-change invalidation (changed max sequence length, SciFact and Quora 10k) | 5,183 of 5,183 and 10,000 of 10,000 vectors recomputed; new version published but not activated |

Not measured: the 100k encoder-change case (would repeat the 12-minute build), concurrent queries during a build, and a clean-room
rebuild's vector-for-vector equality at scale (the unit tests prove it with the hash encoder; the real-encoder runs use the 200-vector
spot check plus exact id equality). The Quora runs are index-only: no relevance claim, and they do not use the SciFact evaluation.

## Failure found while running it, and the fix

During the first benchmark attempt a Windows rename (`os.replace` of a checkpoint file) failed once with `PermissionError`
(a scanner briefly holding the destination). It is reproduced by `tests/test_ingest.py::test_atomic_replace_survives_a_transient_permission_error`
(a flaky `os.replace`) and fixed with a short retry; a persistent failure still raises. The failed run was discarded and the
benchmarks above were rerun from scratch.

## Reproduce (Windows PowerShell)

```powershell
$env:HF_HUB_OFFLINE='1'
.\.venv\Scripts\python -m pytest tests/test_ingest.py -q
.\.venv\Scripts\python -m evidence_search.ingestbench --name scifact --source artifacts/data/scifact/corpus.jsonl --invalidate-check --label "real abstracts, real encoder; ingestion timing only"
# 10k and 100k Quora (index-only) need the local export first (ir_datasets cache; see src/evidence_search/scale.py):
.\.venv\Scripts\python -m evidence_search.ingestbench --name quora10k --source artifacts/ingest/_sources/quora_100000.jsonl --limit 10000 --invalidate-check --label "index-only"
.\.venv\Scripts\python -m evidence_search.ingest build --source scifact --ns scifact-minilm --encoder minilm   # a real, approved build
.\.venv\Scripts\python -m evidence_search.ingest status --ns scifact-minilm
.\.venv\Scripts\python -m evidence_search.ingest rollback --ns scifact-minilm
```
