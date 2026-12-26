# Cache benchmark, variant E

200 sequential validation requests, 101 unique, observed repeat share 0.49 (assumed 0.5). Real-world repetition is unknown: this describes this mix only. Exact-match caches, one variable at a time.

| Condition | n | P50 ms | P95 ms | first-seen P50 | repeat P50 | embed hits/lookups | result hits/lookups | rank mismatches | errors | RSS delta MiB |
|---|---|---|---|---|---|---|---|---|---|---|
| off | 200 | 14.39 | 19.39 | 14.73 | 14.24 | - | - | 0 | 0 | 7.1 |
| embedding_only | 200 | 10.64 | 17.51 | 14.21 | 4.57 | 99/200 | - | 0 | 0 | -3.0 |
| result_only | 200 | 10.14 | 18.26 | 14.39 | 0.20 | - | 99/200 | 0 | 0 | 1.7 |
| both | 200 | 9.31 | 18.09 | 14.68 | 0.20 | 0/101 | 99/200 | 0 | 0 | 1.4 |
