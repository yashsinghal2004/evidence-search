# Evidence Search

A reproducible search engine for scientific abstracts. Type a claim, get **ranked related papers to
inspect**. It retrieves related evidence only: it never judges whether a claim is true, and a retrieval
score is not a confidence.

**Question:** when is neural retrieval or reranking worth the extra latency and compute versus BM25?

![Compare view: BM25 vs hybrid](docs/screenshot.png)
*Real capture (headless Edge) of the compare view on the SciFact build, validation query. The hybrid pipeline
shown here is a benchmark override, hence the "provisional" banner: the frozen decision is BM25.*

## Result (BEIR SciFact, 5,183 abstracts, CPU laptop, single seed)

| system | test nDCG@10 (300 q) | vs BM25, 95% CI | warm P95 latency (HTTP, c=1) |
|---|---|---|---|
| BM25 | 0.671 | - | 16 ms |
| Hybrid (BM25 + own fine-tuned MiniLM) | 0.699 | +0.028 [+0.003, +0.051] | 31 ms |
| + fine-tuned cross-encoder, depth 20 | 0.723 | +0.053 [+0.023, +0.082] | ~2.0 s (pretrained CE measured) |

- **Frozen decision (validation + latency rule): BM25.** On the 121 validation queries BM25 was best (0.708) and every
  reranker missed the 500 ms budget. The test set later showed the learned systems modestly ahead; that disagreement
  is analysed in [docs/analysis.md](docs/analysis.md). The decision was not changed after seeing test results.
- **Limitation:** validation was small and clustered, one seed, laptop hardware, test set now inspected.
- Full tables, training curves, load test, failure drill: [docs/report.md](docs/report.md). Method:
  [docs/experiment_plan.md](docs/experiment_plan.md), [docs/data_card.md](docs/data_card.md).

## Quick start (Windows, Python 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -e ".[dev]"
.\.venv\Scripts\python tasks.py smoke    # offline fixture -> API in process -> expected ranking
.\.venv\Scripts\python tasks.py test
.\.venv\Scripts\python tasks.py serve    # http://127.0.0.1:8000  (offline fixture demo, BM25)
```

Real pipeline (needs `pip install -e ".[ml,onnx]"`, ~0.5 GB of models, ~2 h CPU for training):
`tasks.py data|validate-data|index|eval-dev|mine|train|rerank-dev|train-reranker|benchmark-inference|load-test|drill|freeze|eval-final|report`
(`tasks.py help`; set `HF_HUB_OFFLINE=1` once models are in `models/`). See [STATUS.md](STATUS.md) for what has run.

## Architecture

```
offline:  SciFact -> split(seed 42, grouped) -> mine negatives -> train bi-encoder / cross-encoder -> encode corpus -> index+manifest
online:   query -> BM25 (top100) + dense exact search (top100) -> RRF -> [cross-encoder top-20] -> API/UI
```
Exact search is sensible here: 5,183 x 384 float32 vectors is 8 MB and scans in ~2 ms; ANN would add
complexity and recall loss for no latency gain at this size (the scale experiment, Phase 9, was NOT run).

## Not verified / not done
Docker image build (daemon was off), CI run, Prometheus scrape, usability pilot, GPU FP16 comparison, extra seeds,
D1 epoch 3, Phase 9. Offline fixture demo is labelled in the UI; there is no live deployment.
