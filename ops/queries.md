# Example Prometheus queries (labels are bounded: mode, stage, status, client, frm, to)

- P95 end-to-end latency by mode (ms):
  `histogram_quantile(0.95, sum by (le, mode) (rate(es_request_ms_bucket[5m])))`
- P95 by stage:
  `histogram_quantile(0.95, sum by (le, mode, stage) (rate(es_stage_ms_bucket[5m])))`
- Throughput (successful req/s): `sum(rate(es_requests_total{status="200"}[1m]))`
- Error rate: `sum(rate(es_requests_total{status!="200"}[5m])) / sum(rate(es_requests_total[5m]))`
- Fallback rate: `sum(rate(es_fallbacks_total[5m])) / sum(rate(es_requests_total{mode="auto"}[5m]))`
- Queue depth / in-flight / memory: `es_queue_depth`, `es_inflight`, `es_process_rss_bytes`

`/metrics` and `/admin/*` must not be exposed publicly (bind to localhost or restrict at the proxy).
No scrape was run against a real Prometheus server in this session: config is UNVERIFIED.
