# Neural search engine | Build instructions for a coding agent

## How to use this file

Attach this whole file to an AI coding agent that can edit a repository and run commands. Paste the launch prompt below. The numbered phases also work as individual prompts when the agent has this file in context. Use the review prompt at the end in a fresh session.

### Launch prompt

> Read Neural_Search_Build_Prompt.md in full. Treat the engineering brief and numbered phases as your implementation instructions. Work directly in the current repository. Start by inspecting the environment, then implement and verify the smallest working search path. Continue through the remaining phases in order while resources permit. Do not stop after planning or give me a code dump to assemble. Keep STATUS.md current so the next session can resume. Show actual commands and results. Never invent measurements or silently replace real models with mocks. Do not spend money, publish data, push code remotely or deploy publicly without explicit permission.

## Engineering brief

Act as a senior information retrieval engineer, ML engineer and backend engineer. Build **Evidence Search**, a reproducible search engine for scientific abstracts. A researcher enters a natural-language claim and gets ranked papers to inspect. Let them compare keyword search with a learned ranking pipeline and see where the answers differ. Retrieve related evidence only. Do not infer whether a claim is true, generate conclusions or present a retrieval score as confidence.

**When is neural retrieval or reranking worth the additional latency and compute compared with BM25?** A defensible negative result is valuable. Select the simplest adequate system using the measured evidence.

The portfolio owner already has experience with RAG, agents and vector databases. Prioritize evidence of hands-on training, controlled experiments, serving, performance analysis and engineering judgment. Keep this project independent of employer data and code. Use public data within its terms. Do not add chat, an LLM API, agents, paid services or a distributed architecture to make the stack look larger.

### How to work

- Read repository instructions and preserve existing work. Report OS, Python, CPU, memory, free disk, GPU/VRAM if available, network and Docker availability. Estimate download size, peak memory and runtime for larger tasks. Default to local execution with one process, bounded CPU threads and no paid compute.
- Keep three modes distinct. **Smoke** runs offline on a tiny original fixture with known rankings. **Benchmark** runs real models over the full SciFact corpus. **Scale** is a separate optional index experiment. Never mix their numbers.
- Use Python 3.11 or a mutually supported version, a pyproject and a reproducible lockfile. Check current package compatibility before pinning. Prefer PyTorch, Sentence Transformers, ir_datasets, ir_measures, a maintained BM25 implementation, NumPy, FastAPI, Pydantic, pytest, Ruff, Docker and a minimal browser UI. Add ONNX Runtime in a separate dependency group. Keep GPU-only packages optional.
- Use one shared retrieval library for the CLI, evaluation and API. Separate data, training, indexing, ranking, evaluation, serving and reporting modules. Use typed configs, clear functions and structured logs. Keep artifacts outside source control. No credentials, private data, raw query logs or downloaded model weights in Git.
- Record the Git revision and dirty status, config hash, seeds, data fingerprints, model and tokenizer revisions, package versions, device and timings per run. Use unique run directories. Save configs, metrics, per-query scores, rankings and error logs in machine-readable files. Generate reports from these files. Local JSON/CSV is sufficient.
- At each phase run the checks, fix failures, and write actual results, artifact paths, pending work and the exact next command to STATUS.md. Include a short explanation of one decision and a limitation I should understand. If blocked by a download, hardware or environment, keep working on independent pieces. Clearly mark unexecuted stages and give exact resume commands. Do not pass a real-model test using a stub.
- Maintain a short README from day one. Implement the commands listed below as working Make targets or documented equivalents. Provide a help command. Never mark an untested workflow as verified.

### How to judge progress

- **First usable version** includes phases 1–4 plus a simple comparison page from phase 6. Show actual baseline rankings and a real training run as soon as possible.
- **Portfolio release** includes phases 1–8 with a verified trained retriever, pretrained reranker, reproducible report and runnable demo. Disclose any unexecuted experiments, especially reranker training or hardware-specific optimizations. Never delay the core release for the optional scale experiment.
- **Proof of understanding** comes from the owner running a comparison and explaining an unexpected result. After each phase leave a short exercise in LEARNING.md that asks me to predict an outcome, change one variable on validation and interpret the difference. Keep the frozen test set out of these exercises.

## Phase 1 | Build a working vertical slice

Create a tiny, original offline corpus with at least 12 documents and six queries. Include an exact term, a paraphrase, a multi-relevant query, a tied score, an out-of-vocabulary query and an empty result case. Write the expected relevance judgments by hand. Implement indexing, BM25 retrieval, a basic CLI, one API route and an offline test before adding neural components.

Use string IDs throughout. Define a common search result with document ID, title, snippet, rank, raw stage scores if available and source ranks. Break ties deterministically by document ID. Validate empty input and top-k. Do not return arbitrary zero-score BM25 matches when there is no token overlap.

**Acceptance:** From a fresh checkout, after dependency installation, `make smoke` builds the fixture, runs a query through the API in process and checks the expected ranking without downloading data or models. `make test` and `make lint` pass. A separate command demonstrates one real CLI search.

## Phase 2 | Establish a credible evaluation protocol

Use `ir_datasets` with `beir/scifact/train` and `beir/scifact/test`. The expected shared collection has 5,183 documents, 809 training queries and 300 test queries. Verify these against the actual version. A relevance judgment, or qrel, maps a query to a document and its relevance grade. Verify unique IDs, valid qrel references, text fields, counts and download integrity for the training data now. Defer test qrel checks to the final evaluator. Record discrepancies and fail clearly on mismatches. Save a data card with sources, terms, citations, coverage and limitations. Do not redistribute data or weights without permission.

1. Use the train split alone to build a deterministic validation split of about 15% of the official training queries with seed 42. Group identical normalized queries and, where practical, queries linked to the same positive paper to reduce leakage. Persist split IDs. Audit near-duplicates and overlap. The corpus is shared by design. Document the split and any remaining overlap.
2. Keep official test labels inaccessible to training, negative mining, tuning, demo-example selection and checkpoint selection. Use only training and validation during development. Separate the final evaluator from all tuning commands. Treat this as supervised in-domain retrieval. Never describe it as zero-shot.
3. Use document-level nDCG@10 as the primary quality metric. Report Recall@10, MRR@10 and first-stage Recall@100 as supporting metrics. Use ir_measures or an equivalent verified implementation. Include all judged queries in the denominator, even when the run retrieves nothing. State how missing judgments are treated. Use unique ranks to preserve deterministic ties in the evaluation library.
4. Write hand-calculated tests. With one relevant document at rank 2, RR@10 is 0.5, Recall@10 is 1 and nDCG@10 is about 0.63093. With two relevant documents and one found in the top 10, Recall@10 is 0.5. An empty ranking for a judged query scores zero. Reject duplicate IDs in a ranking.
5. Write the experiment plan before training. Freeze the candidate systems, search depths, validation selection rule, quality tolerance and latency budget. Suggested decision rule for the demo machine: prefer the fastest system within 0.01 absolute nDCG@10 of the best eligible validation system, targeting warm P95 under 500 ms at concurrency 1 and fewer than 1% request failures. These are design targets, not promised results. If none qualifies, report the miss and identify the measured trade-off. Keep a fast BM25 mode available.

**Acceptance:** `make data` and `make validate-data` produce a versioned manifest and split audit. Tests detect split contamination, missing queries and invalid qrels. Evaluation code is shared across experiments.

## Phase 3 | Build the baselines and hybrid search

- **A — BM25.** Index title and abstract. Document the tokenizer, casing, punctuation, stop words and BM25 parameters. Start with k1=1.2 and b=0.75. Explain how terms with digits and hyphens are handled.
- **B — pretrained dense retrieval.** Use `sentence-transformers/all-MiniLM-L6-v2`. Encode title plus abstract with the model's native pooling and length limit. Record the fraction truncated. Normalize vectors and use exact inner-product search over a contiguous float32 matrix. Check the actual embedding dimension and document mapping. Reuse indexed embeddings. No external vector service is needed at this size.
- **C — hybrid retrieval.** Take the top 100 from each baseline. Fuse by document ID using reciprocal rank fusion, summing 1/(60 + rank) for each list containing the document. Ranks start at 1. Missing contributions are zero. Do not add incompatible raw scores.
- Keep document preprocessing fixed within every controlled comparison. Cache by corpus hash, model revision or checkpoint hash, preprocessing, pooling, token limit, precision and normalization. Refuse stale or mismatched indexes. Save a manifest and use atomic index updates.
- Compare A, B and C on validation. Save per-query rankings, stage latencies and examples of each method winning or failing. Check whether title-only or truncated content explains misses before changing preprocessing.

**Acceptance:** `make index` and `make eval-dev` produce genuine baseline results. Unit tests cover cosine equivalence, stable ties, RRF math, missing candidates, index reload and stale-index rejection. An API query and CLI query with the same config return identical IDs in the same order.

## Phase 4 | Train the retriever yourself

Implement a real PyTorch/Sentence Transformers training job starting from B. Save the source code, preprocessing, training curve, checkpoint and configuration. A pretrained model download alone never counts as fine-tuning.

1. Construct training pairs from positive training judgments only. For each training query retrieve top candidates using frozen BM25 and the original dense model. Remove all known positives for that query, duplicate texts and near-copies of positives. Sample one plausible hard negative per positive from ranks 5–50 when available. Log the source, ranks, filtering and fallback counts. Unjudged candidates may be relevant. Inspect a deterministic sample and document this risk.
2. Run two matched experiments. **D0** uses positive pairs and in-batch negatives. **D1** adds the mined hard negatives. Use MultipleNegativesRankingLoss or a verified equivalent contrastive objective. Prevent duplicates and cross-query known positives from becoming in-batch negatives with a suitable sampler or mask. Add a unit test. Explain the loss and show one real training example with document IDs.
3. Start with seed 42, learning rate 2e-5, physical batch 16 if memory permits, warmup ratio 0.1, normalized embeddings, gradient clipping at 1 and up to 3 epochs. Use mixed precision only on compatible hardware. Reduce physical batch size when necessary and record it. Gradient accumulation does not enlarge the pool of in-batch negatives. Keep matched experiments comparable.
4. First run a tiny real-model training sanity check that verifies finite loss, changed weights, checkpoint reload and a rebuilt index. Then run full training. Re-encode the corpus for each evaluated checkpoint. Select checkpoints by validation nDCG@10. Retain the original baseline if it wins. If feasible, repeat the main comparison with two more seeds and report variability separately.
5. Evaluate D0 and D1 as dense-only systems. Also evaluate **E**, BM25 fused with the better validation-selected trained retriever using the same RRF settings as C. Publish failures alongside gains.

**Acceptance:** `make mine`, `make train-smoke`, `make train` and `make eval-dev` are reproducible. Training has no dependency on test qrels. Confirm that weights changed and the served index uses the correct checkpoint. Provide an optional GPU notebook or script using the same training modules if local CPU training is too slow.

## Phase 5 | Test reranking and optimize inference

**F — pretrained reranker.** Choose C or E using validation quality. Use the chosen hybrid for the hybrid API mode, its corresponding encoder for dense mode and a validation-selected reranker for rerank mode. Freeze this first stage and cache its candidates. Score query-document pairs with `cross-encoder/ms-marco-MiniLM-L6-v2` in batches. Sort by raw relevance score. Compare reranking 10, 20 and 50 documents on validation. Preserve the remaining candidates in their prior order. Record the selected depth, padding, truncation, batch size and latency. Report candidate recall at the chosen depth. Explain why the reranker cannot recover missing candidates.

**G — supervised reranker.** Run a bounded fine-tuning experiment using only training positives and mined training negatives. Start with one positive and up to three filtered candidates per query, a small learning rate such as 1e-5 and one epoch. Use a single-logit binary cross-entropy objective and verify there is no double sigmoid. Keep the same validation candidates and depth as F. Log the limitations of treating unjudged examples as negatives. Do not assume that G beats F. If compute is constrained, prioritize completing F, the API and the benchmark before G. Label G pending until actually run.

**Optimization experiment.** Export the selected reranker to ONNX FP32 and then dynamically quantize it to INT8 for a compatible CPU. Compare PyTorch FP32, ONNX FP32 and ONNX INT8 on identical pairs, candidates and hardware. Validate tokenization, output shape, finite logits, FP32 numerical agreement, top-10 overlap, nDCG change, model bytes, peak process memory, throughput and latency. Report the tolerance used and investigate mismatches. Compare FP16 with FP32 separately on the same supported GPU if available. Do not attribute a CPU-versus-GPU difference to precision. Model weight quantization and vector index compression are different experiments.

**Acceptance:** `make rerank-dev`, `make train-reranker` and `make benchmark-inference` produce separate run records. Include a regression test for candidate preservation, correct ordering and batch consistency. Keep the original model available if optimization degrades quality or speed.

## Phase 6 | Ship a search product a reviewer can try

Build one FastAPI service and a lightweight, responsive web page served from the same origin. Use a single local process initially. Load models and indexes once at startup. Keep the implementation simple enough to explain in an interview.

- Implement `POST /v1/search` with a request such as `{"query":"effects of sleep on memory","mode":"auto","top_k":5}`. Support bm25, dense, hybrid, rerank and auto. Auto uses the frozen validated choice. Before selection, default to BM25 and mark the build as provisional. Make each candidate reachable by a benchmark-only server configuration so every eligible system can be timed directly. Accept top_k from 1 to 10 and a nonblank query up to 500 characters. Validate mode and length. Provide a documented example response generated by a real run.
- Return request ID, actual pipeline used, data/model version, stage timings, fallback reason when applicable and ranked documents with title, excerpt, ID, source ranks and any comparable stage scores. Only show verified source links. Avoid interpreting raw scores as probabilities. Do not invent paper URLs or citations.
- Provide `GET /health/live`, `GET /health/ready` and `GET /metrics`. Enforce bounded concurrency, a queue limit, timeouts and sensible error codes. Avoid blocking the event loop or starting unbounded inference jobs. Handle model unavailability, saturation and index mismatch explicitly. For auto mode, degrade to working retrieval if the reranker fails and make this visible. A specifically requested unavailable mode should fail clearly. Do not count a fallback as a successful reranker request in benchmarking.
- Track request count, latency histograms by stage and mode, error rate, fallback rate, queue depth, process memory and active model version. Use bounded metric labels. Avoid queries, document text or user IDs in telemetry. Provide a local Prometheus scrape config and a small dashboard or example queries for P95, errors and throughput. Restrict operational endpoints if publicly hosted.
- Design the homepage around a single search box, three real validation examples and a **Compare with BM25** action. Present baseline and selected results side by side on desktop and stacked on mobile. Show rank changes, highlighted matching terms, clear stage timings and a link to the benchmark report. Label lexical highlights as keyword matches. Provide keyboard controls, legible contrast, loading, empty, error and degraded states. Escape user and corpus text.
- Add one useful feedback action per result, such as “Relevant” or “Not relevant”. Store only opt-in, minimal feedback locally with request ID, document ID, model version and rank. Keep it separate from official judgments. For a small usability pilot, define a task, request consent and measure completion and user feedback. Never invent participants or claim real adoption from load tests.

**Acceptance:** `make serve` starts the app. Test the complete request path, invalid input, missing model, simulated timeout, overloaded service, unavailable index and safe HTML display. Verify one real search through a browser when available. Save an actual screenshot or short walkthrough. An offline fixture demo must be visibly labeled.

## Phase 7 | Measure end-to-end performance and freeze the decision

Use a repeatable HTTP benchmark with a fixed set of shuffled validation queries and top_k=10. Exclude browser comparison calls. Test BM25, the best hybrid, the reranked variant and the optimized variant separately. Disable result caching or report cached results as a separate scenario.

1. Record CPU, GPU if any, RAM, thread counts, process count, runtime, model revisions, client location and whether the load generator shares the server host. Measure cold start separately. Warm up with 30 requests per mode.
2. Start at concurrency 1 and 4. Try 16 only if stable. For each measured configuration target three 60-second runs. Record sample counts, P50, P95, P99, successful requests per second, timeouts, non-2xx responses, fallbacks, peak memory and stage times. Flag small samples and avoid strong tail-latency claims when counts are low. Synchronize GPU timings where appropriate. Capture raw outputs. A short smoke run is not a full load test.
3. Verify that the endpoint returns the expected rankings under load. Include a failure drill with the reranker unavailable. Demonstrate recovery. Avoid coordinated benchmarking against third-party or publicly hosted services.
4. Compute cost per 1,000 successful requests only when a defensible hourly price is available. Use hourly price × 1,000 / (3,600 × sustained successful requests per second) for a stated utilization scenario. State assumptions, pricing source, date, exclusions and whether measured or estimated. Otherwise report compute seconds and memory, and leave monetary cost unreported.
5. Use the predeclared validation rule to choose the serving pipeline. Save a read-only selection manifest with config, preprocessing, data, model and index fingerprints, variants for final comparison, primary comparison against BM25 and the decision rationale. No test-based model selection.
6. Only now run the final evaluation on the official 300 test queries for the frozen variants in one controlled pass. Disable accidental test access from ordinary commands. Save per-query metrics, data and run IDs. Report the primary paired nDCG@10 difference with a seeded 95% query-bootstrap interval using 10,000 resamples. State limitations from related queries, incomplete judgments and the small sample. Report all measured variants, including losses. If further changes follow, document that this test set has already been inspected.

**Acceptance:** `make load-test`, `make freeze`, `make eval-final` and `make report` produce a verifiable quality-versus-latency chart and tables. Label which numbers come from held-out test queries and which come from validation traffic. Never infer end-to-end P95 by summing stage P95s. Keep skipped rows explicitly marked as unmeasured.

## Phase 8 | Package the evidence for hiring teams

1. Provide a CPU Dockerfile running as a non-root user, sensible resource settings, a tested local launch command and a separate artifact preparation step. Ship a small offline demo profile and a real-model profile with checksummed artifacts. Do not train or download large unpinned files on every server start. Document rollback to a known-good index/model pair. Provide a one-host deployment guide with TLS, rate limits, access controls, resource estimates and teardown steps. Only publish after authorization.
2. Add CI for formatting, lint, unit tests, API contracts, offline smoke and a container build when supported. Separate the heavier integration job. Use a fixed validation subset for regression tests and justify any tolerance. Do not run official test scoring on every commit.
3. Make the README useful in the first screen. Include the user problem, one real screenshot, best measured result with its baseline and hardware, a limitation, quick start and a direct link to the methodology. If the experiment is incomplete, say so. Add a simple diagram separating offline training/indexing from online retrieval. Explain why exact search is sensible here.
4. Write a concise experiment report with the baseline table, quality-versus-latency plot, candidate recall, training curves, configuration links and error analysis. Inspect at least 10 real failures or regressions if available. Categorize misses such as vocabulary mismatch, ambiguous terms, truncation, numerical qualifiers and incorrect reranking. Show one case where BM25 wins and one where a learned method wins if observed. Distinguish unlabeled results from confirmed wrong results.
5. Produce two résumé bullets using only verified figures linked to run artifacts. State benchmark size and conditions. Report absolute metric change and distinguish it from relative percentage improvement. If numbers are missing, give a factual implementation-only bullet. Avoid “production scale”, “state of the art”, “served users” and “saved money” unless directly established.
6. Write a 90-second demo script and an interview guide. Include ten questions answered from this repo with links to code, metrics or failure examples. Explain hard negatives, leakage, in-batch negatives, truncation, RRF, candidate recall, nDCG vs MRR, quantization trade-offs, overload and what would change at a million documents. Include one experiment the owner should rerun personally and how to interpret either outcome.

**Acceptance:** Reproduce the documented smoke run from a clean directory. Check all links, commands and artifact references. Report exactly which workflows ran and what remains unverified. Never report a live deployment without a working URL that was actually tested. If hosting is unavailable, provide a local demo and a recording script instead.

## Optional phase 9 | Demonstrate index scale separately

Only after the core deliverables work, run a separate exact-vs-approximate nearest-neighbor benchmark. Use an authorized public collection such as the BEIR Quora corpus if its terms permit the intended use. Start with a deterministic 100,000-document sample, frozen pretrained embeddings and disjoint held-out query texts. Remove exact query-text matches from the benchmark corpus or document the filtering policy. Estimate disk, encoding time and memory first. Do not duplicate SciFact documents to simulate scale.

Compare exact normalized inner-product search with FAISS HNSW using the same vectors and metric. Sweep efSearch at fixed M and efConstruction. Measure build time, serialized index size, peak RAM, warm search P95, throughput and mean top-10 overlap against exact neighbors. Separate query encoding from index search. This overlap measures ANN fidelity, not human relevance. Keep results separate from SciFact. If the smaller exact index wins on simplicity or latency, explain that outcome. Avoid claiming a larger tested corpus than the artifacts prove.

## Continuation prompt for a later session

> Read Neural_Search_Build_Prompt.md, STATUS.md, existing code and run manifests. Check what actually works. Reproduce the last successful check, then continue from the first unmet acceptance criterion. Keep completed artifacts intact. Do not rerun a finalized test set for tuning. If a task requires unavailable compute, prepare the exact portable command and continue independent implementation. End with verified results and unresolved limitations.

## Independent review prompt

> Audit this repository as a skeptical senior search engineer. Check the code and actual run files rather than relying on README claims. Reproduce the offline smoke test. Trace one query from preprocessing through ranking to API response and evaluation. Check train/test separation, false negatives, stale indexes, qrel handling, selection bias, fairness of timing comparisons, fallback accounting, and unsupported résumé claims. Rank findings by severity and cite file paths and concrete evidence. Fix reproducible implementation bugs and add regression tests. If a bug invalidates measurements, flag affected reports and withhold the claims. Do not silently regenerate or tune against held-out results. Give me the five hardest interview questions this implementation raises and point to the evidence needed to answer each.

## Technical references for the coding agent

Check the installed versions and current documentation before using specific APIs.

- [BEIR dataset splits and schemas](https://ir-datasets.com/beir.html#beir/scifact)
- [BEIR dataset reference](https://github.com/beir-cellar/beir/wiki/Datasets-available)
- [Bi-encoder model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [Cross-encoder model card](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2)
- [Sentence Transformers training losses](https://www.sbert.net/docs/package_reference/sentence_transformer/losses.html)
- [Cross-encoder training losses](https://www.sbert.net/docs/package_reference/cross_encoder/losses.html)
- [Inference backends and quantization](https://www.sbert.net/docs/sentence_transformer/usage/efficiency.html)
- [IR metric definitions](https://ir-measur.es/en/latest/measures.html)
