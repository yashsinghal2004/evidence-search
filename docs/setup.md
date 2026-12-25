# Setup, reproduction and resume commands

Every command below was run in a clean copy of the repository (fresh virtual environment, no
checkout-relative state) unless marked **not re-run**. Run all commands from the repository root;
paths in manifests and configs are relative to it.

## 1. Offline demo (no models, no downloads)

Windows PowerShell:
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -c requirements/constraints-light.txt -e ".[dev]"
.\.venv\Scripts\python tasks.py smoke      # fixture -> API in process -> hand-derived rankings
.\.venv\Scripts\python tasks.py test
.\.venv\Scripts\python tasks.py serve      # http://127.0.0.1:8000 (labelled OFFLINE FIXTURE DEMO, BM25 only)
```
Linux / macOS:
```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -c requirements/constraints-light.txt -e ".[dev]"
python tasks.py smoke && python tasks.py test && python tasks.py serve
```
`requirements/constraints-light.txt` pins the dependency tree of a clean install (generated on
Windows; platform-specific entries such as `colorama` are ignored elsewhere).

## 2. Installed wheel, outside the checkout
```bash
python -m build --wheel
python -m venv /tmp/w && /tmp/w/bin/pip install -c requirements/constraints-light.txt dist/*.whl
cd /tmp && /tmp/w/bin/python -m evidence_search.selfcheck --spawn   # UI, examples, health, metrics, search over HTTP
```
The wheel carries the UI (`static/`), the example queries and the 14-document fixture.

## 3. Real SciFact pipeline

```bash
pip install -c requirements/constraints-ml.txt -e ".[dev,ml,onnx,bench]"
python tasks.py fetch-models        # both public base models at pinned commits, verified by sha256 (about 175 MB)
python tasks.py verify-models
python tasks.py doctor              # offline: which artifacts exist, and the command that creates each missing one
```
Models are never downloaded at server start; set `HF_HUB_OFFLINE=1` (the `serve-scifact` task does).
`fetch-models` was run against an empty directory and verified against the lock file.
`tasks.py data` and the later stages need ir_datasets network access once.

| stage | command | notes |
|---|---|---|
| data | `tasks.py data` then `tasks.py validate-data` | SciFact + seeded, grouped validation split |
| base index | `tasks.py index` | MiniLM embeddings of 5,183 abstracts |
| baselines | `tasks.py eval-dev` | validation only |
| hard negatives | `tasks.py mine` | train queries only |
| retrievers D0/D1 | `tasks.py train` (add `--tag NAME` to keep earlier checkpoints) | about 1 h CPU; existing checkpoints/indexes are never overwritten |
| first-stage candidates | `tasks.py first-stage` (hybrid and BM25) or `tasks.py rerank-dev` (also scores F) | validated before use |
| fine-tuned reranker G | `tasks.py train-reranker --preflight`, then `tasks.py train-reranker` | needs no hidden arguments; see below |
| frozen selection | `tasks.py freeze --out artifacts/serving/<new>/selection_manifest.json` | refuses to overwrite an existing manifest |
| report | `tasks.py report --check`, then `tasks.py report --out docs/report.md` | pinned run IDs, consistency-checked |

`tasks.py <task> [args]` forwards extra arguments to the task's command(s); `tasks.py <task> --dry-run`
prints the resolved commands. `tasks.py help` lists everything.

### Reranker G: what `train-reranker` resolves for you
1. validation candidates: the hybrid first-stage run pinned in the selection manifest (or `--first-stage PATH|RUN_DIR`),
   validated for split = validation, retriever = hybrid, built on the manifest-selected D1 index, 100 candidates per query,
   all 121 validation query ids, all ids in the corpus. It fails before any model loads if one of these is wrong.
2. training negatives: mined for TRAIN queries with the base-MiniLM hybrid (`--index-dir`, default `artifacts/index/minilm-base`).
   The run config records both ("negative_miner" and "validation_candidates") because they are different retrievers.
3. output: `artifacts/models/reranker-<run name>` (never overwrites; `--out` to choose). To serve it, add it under `rerankers`
   in `configs/variants.scifact.json` together with its sha256 pins.
`--preflight` (alias `--dry-run`) prints every resolved path and exits without training.

### Resuming without retraining
All historical checkpoints, indexes and run directories are kept. If a checkpoint is missing, `tasks.py doctor` names it and
the command that rebuilds it. A rebuilt checkpoint gets its own tag/run ID and different hashes; do not attribute old
timings or metrics to it.

## 4. Serve the real pipelines
```bash
python tasks.py serve-scifact       # variants A, B, D1, E, F, G from configs/variants.scifact.json; about 0.8 GB RSS
python -m evidence_search.cli search "Activation of PPM1D enhances p53 function." --variant G --config configs/variants.scifact.json
```
The server refuses to start if any weight/tokenizer hash differs from the pins in the config or an index was built from
other weights or another corpus. `EVIDENCE_VARIANTS=A,E` loads a subset.

## 5. Benchmarks
```bash
python tasks.py serve-benchmark --wiring                 # short check
python tasks.py serve-benchmark --reuse-offline runs/<wiring run>   # full run, about 35 min, keep the machine idle and on AC power
python -m evidence_search.servebench report --run runs/<full run>   # docs/serving_benchmark.md
python tasks.py scale-test                               # FAISS 100k experiment (pip install -e ".[scale]")
```
