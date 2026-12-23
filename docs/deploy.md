# One-host deployment guide (NOT performed; nothing here is live)

- Image: `docker build -t evidence-search .` (offline fixture profile). UNBUILT in this session: the Docker daemon was not running.
- Real-model profile: prepare artifacts first (`tasks.py data`, `index`, train), then mount `artifacts/` and `models/` read-only and set
  `EVIDENCE_CORPUS`, `EVIDENCE_INDEX`, `EVIDENCE_MODEL`, `EVIDENCE_RERANKER=1`. The server refuses stale indexes at startup and downloads nothing.
- Rollback: keep the previous `artifacts/index/<name>` + checkpoint pair and the previous `selection.json`; point the env vars back and restart.
- Resources (measured locally): BM25 ~150 MB RSS; hybrid ~665 MB; rerank ~890 MB; cold start 6 / 15 / 30 s. Reranking needs ~1.9 s CPU per query.
- Hardening before any public exposure: TLS at a reverse proxy, per-IP rate limits, block `/metrics` and `/admin/*`, `EVIDENCE_ENABLE_ADMIN` unset, `MAX_CONCURRENCY` <= cores/3.
- Teardown: `docker rm -f es`; delete the volume holding `feedback/`.
