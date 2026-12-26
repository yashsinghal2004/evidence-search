# FAISS exact vs HNSW at 100,000 documents (scalability experiment)

_Run `20261224-scale-test-100k`. Separate from the SciFact relevance evaluation: no relevance labels are used. Collection: BEIR Quora, **100,000 distinct documents** and **1,000 disjoint query texts** (no exact query text appears in the corpus sample; seed 42). Encoder: sentence-transformers/all-MiniLM-L6-v2 (pretrained, unit-norm float32, max_seq_length 128). Inner product on identical vectors; build and batched throughput use 6 threads; batch-one latency uses 1 thread for both index types; faiss 1.16.1._

| index | build s | serialized MiB | P50 ms | P95 ms | P99 ms | batched q/s | mean top-10 overlap with exact | sampled peak RSS MiB |
|---|---|---|---|---|---|---|---|---|
| IndexFlatIP (exact) | 0.1 | 146 | 16.41 | 23.83 | 29.22 | 2280 | 1.000 | 598 |
| HNSW M=32 efC=200 efSearch=16 | 41.4 | 172 | 0.18 | 0.36 | 0.53 | 16351 | 0.959 | 485 |
| HNSW M=32 efC=200 efSearch=32 | 41.4 | 172 | 0.35 | 0.75 | 1.24 | 8947 | 0.986 | 486 |
| HNSW M=32 efC=200 efSearch=64 | 41.4 | 172 | 0.56 | 1.12 | 1.83 | 5882 | 0.997 | 486 |
| HNSW M=32 efC=200 efSearch=128 | 41.4 | 172 | 1.01 | 1.72 | 2.55 | 3292 | 0.999 | 486 |
| HNSW M=32 efC=200 efSearch=256 | 41.4 | 172 | 1.80 | 3.07 | 5.05 | 2011 | 1.000 | 486 |

Query encoding (separate, batch of one, MiniLM on CPU): P50 11.8 ms, P95 55.6 ms, P99 111.3 ms. This is paid on every query whichever index is used. Document encoding: 521 s.

## What these numbers support

- HNSW reaches >= 0.95 top-10 overlap with exact search at efSearch=16 with P50 0.18 ms versus 16.41 ms for exact search (91.9x).
- Exact search at this size costs P50 16.41 ms per query on one thread, against 11.8 ms to encode the query: search is the larger share, so an ANN index can matter.
- HNSW costs 41 s to build (vs 0.1 s) and 172 MiB on disk (vs 146 MiB; MiB = 2^20 bytes).
- Limits: one collection, one encoder, one machine, one seed; Quora questions are short and unlike scientific abstracts; overlap with the exact top-10 measures approximation error, not relevance. Results at other sizes are not implied.
