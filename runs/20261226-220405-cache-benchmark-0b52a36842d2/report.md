# Cache benchmark, variant G

60 sequential validation requests, 33 unique, observed repeat share 0.45 (assumed 0.5). Real-world repetition is unknown: this describes this mix only. Exact-match caches, one variable at a time.

| Condition | n | P50 ms | P95 ms | first-seen P50 | repeat P50 | embed hits/lookups | result hits/lookups | rank mismatches | errors | RSS delta MiB |
|---|---|---|---|---|---|---|---|---|---|---|
| off | 60 | 1703.39 | 1794.44 | 1702.03 | 1703.39 | - | - | 0 | 0 | 130.1 |
| embedding_only | 60 | 1701.68 | 1809.39 | 1704.55 | 1700.95 | 27/60 | - | 0 | 0 | -111.8 |
| result_only | 60 | 1386.10 | 1810.19 | 1698.57 | 0.23 | - | 27/60 | 0 | 0 | -25.6 |
| both | 60 | 1447.44 | 1849.67 | 1807.36 | 0.27 | 0/33 | 27/60 | 0 | 0 | 24.1 |
