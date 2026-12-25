# One-host deployment guide (nothing here is live; no public deployment exists)

## Images (one Dockerfile, two targets)
| target | contents | verified |
|---|---|---|
| `lite` (default) | wheel with UI, examples, the 14-document fixture; BM25 only; non-root uid 10001; writable `/app/feedback`; `/report` served from `/app/docs/report.md` | built (295 MB) and checked over HTTP with `python -m evidence_search.selfcheck --url ... --expect-report yes`: 15/15 passed, `fixture_demo=true`, `/report` 200 |
| `ml` | `lite` + CPU PyTorch, sentence-transformers, the ML pins; **no models or indexes inside** | see "ml image" below |

```bash
docker build --target lite -t evidence-search:lite .
docker run -d -p 8000:8000 --name es evidence-search:lite
python -m evidence_search.selfcheck --url http://127.0.0.1:8000 --expect-report yes
```

## ml image with prepared artifacts
Prepare artifacts on the host first (docs/setup.md), then mount them read-only; the container never downloads anything:
```bash
docker build --target ml -t evidence-search:ml .
docker run -d -p 8000:8000 --name es-ml \
  -v "$PWD/models:/app/models:ro" -v "$PWD/artifacts:/app/artifacts:ro" \
  -v es-feedback:/app/feedback \
  -e EVIDENCE_CORPUS=/app/artifacts/data/scifact/corpus.jsonl -e EVIDENCE_VARIANTS=A,E,G \
  evidence-search:ml
```
`EVIDENCE_VARIANTS` limits memory (A+E+G about 0.7 GB; all six variants about 0.85 GB). Startup refuses mismatched weights,
tokenizers, indexes or corpus (hash pins in `configs/variants.scifact.json`). Then check with
`python -m evidence_search.selfcheck --url http://127.0.0.1:8000 --real`.

## Metrics and Prometheus
`GET /metrics` is Prometheus text exposition with `# TYPE` lines; labels are bounded (mode, variant, status, client, stage) and never
contain query text (tested). A local Prometheus (`prom/prometheus` in Docker, `ops/prometheus.yml` as the template, target
`host.docker.internal:<port>`) scraped a running server: target `up`, `es_requests_total` and `es_inflight` queryable.

## Rollback
A bundle is the config plus the weights, tokenizers, indexes and corpus it pins. Starting a server on a bundle whose pins do not match
(wrong weights hash, or an index built by other weights) raises before the app exists, so no request is ever served from it
(`tests/test_variants_real.py::test_rollback_rejects_mismatched_bundle_before_traffic_then_recovers`, real weights). To roll back:
keep the previous config file next to the new one, stop the new process, start with `EVIDENCE_VARIANTS_CONFIG=<previous>`, then check
`/health/ready` (200) and a known validation query (query 211 with variant E returns the saved first-stage top-10). The test performs
exactly that sequence in process; it demonstrates the mechanism, not a live deployment.

## Operations
- Limits: `MAX_CONCURRENCY` (default 2), `MAX_QUEUE` (8), `TIMEOUT_S` (5; wait plus execution). Keep `MAX_CONCURRENCY` <= cores/3 for rerank variants.
- Measured on the dev laptop (docs/serving_benchmark.md): A about 0.3 GB RSS, E 0.6 GB, F/G 0.9 GB; cold start 7 / 17 / 13 s; F and G need about 1.9 s of CPU per query.
- Rollback: keep the previous index + checkpoint pair and config; change the config path and restart. Fault injection (`/admin/fault`) exists only with `EVIDENCE_ENABLE_ADMIN=1`; leave it unset.
- Before any public exposure: TLS at a reverse proxy, per-IP rate limits, block `/metrics` and `/admin/*`.
- Teardown: `docker rm -f es es-ml`; delete the feedback volume.
