# RAG upgrade: what changed, what it measured, what it did not fix

Status 2026-12-27. Every number below is on the **development set** (29 author-written questions over 24 invented abstracts) or on
the **SciFact validation split**. None is held-out, none is human-reviewed. The raw captures are committed in
[docs/captured/](captured/): [verifier_eval.json](captured/verifier_eval.json), [generator_matrix.json](captured/generator_matrix.json),
[ragmetrics_extractive.json](captured/ragmetrics_extractive.json), [ragmetrics_qwen_sentence.json](captured/ragmetrics_qwen_sentence.json),
[multi_query_eval.json](captured/multi_query_eval.json). The per-run directories are local (`runs/` is git-ignored apart from the
force-added release runs); the commands at the bottom reproduce them.

Principle used throughout: **every new capability is opt-in, measured against the current default before it is offered, and the
default is promoted only if the measurement supports it.** Nothing here was promoted to a default.

| # | Gap named in the review | What was done | Measured result | State |
|---|---|---|---|---|
| 1 | Verifier is a word-overlap heuristic | `rag/nli.py`: NLI entailment verifier (DeBERTa-v3-xsmall, pinned) combined with the deterministic vetoes | false support 2/18 to 0/18; false reject 9/18 to 1/18 on 36 labelled pairs | **opt-in** (`EVIDENCE_VERIFIER=nli-tolerant`) |
| 2 | Real LLM lost to extractive | sentence-handle citations, JSON-schema decoding, labelled fallback when the generator abstains | correct 11/19 to 12/19 (noise); p50 1273 to 290 ms; the 7 misses are all "model proposed no claim" | extractive stays default; generation **still does not beat it** |
| 3 | No independent evaluation | `rag/ragmetrics.py`: context precision/recall, faithfulness (independent NLI judge), answer relevancy, citation precision/recall | dev set is too easy to discriminate (context metrics 1.0) | tooling done; **no held-out set, no human reviewer** |
| 4 | Basic chunking | sentence-overlap windows (`overlap`), exact spans preserved | not measured (dev corpus has one passage per abstract) | opt-in, off |
| 5 | Lexical passage selection | cross-encoder relevance and MMR in `build_passage_map` | not measured, same reason | opt-in, off |
| 6 | No query-side techniques | follow-up condensation (`history`), LLM rewrite, multi-query RRF | multi-query: nDCG@10 +0.007 on 121 queries (22 better, 17 worse) = noise | condensation available; multi-query **off, not recommended** |
| 7 | No streaming | `POST /v1/answer/stream` (server-sent events, staged) | covered by tests | done; no token streaming, by design |
| 8 | Thin evidence behind the default | nothing: this needs data and people, not code | unchanged | **open** |

A correction to the review: retrieval is already at **whole-abstract** granularity and passages are cut from the retrieved
documents afterwards, which is the parent-document pattern. Chunk-level retrieval would matter for long documents, not for abstracts.

## 1. Model-based verifier

`NliSupportVerifier` implements the unchanged `verify(claim, cited_texts)` interface. A claim is supported only if (a) no
deterministic veto fires and (b) the NLI model says the cited text entails it (P(entailment) >= 0.8) and does not contradict it
(P(contradiction) < 0.5). The deterministic rules stay because NLI models are weak at exactly those things: numbers and units,
role reversal, population, universal scope, dropped hedges, and a new correlation-to-causation rule ("associated with" in the
source, "prevents" in the claim). In `nli-tolerant` mode a confident entailment (>= 0.9) may override only the lexical-overlap
rules and the negation-cue lexicon, which is what rejects honest paraphrases.

36 labelled (evidence, claim, supported?) pairs, `evals/answer/verifier_pairs.jsonl`, split into a calibration and a check half:

| Verifier | split | accuracy | unsupported claims let through | faithful claims withheld |
|---|---|---|---|---|
| heuristic-support-1 | all | 0.69 | 2/18 | 9/18 |
| NLI, strict | all | 0.75 | 0/18 | 9/18 |
| **NLI, tolerant** | all | **0.97** | **0/18** | **1/18** |
| NLI, tolerant | check half only | 0.94 | 0/9 | 1/9 |

How far to trust this: the pairs are author-written and unreviewed. I set the thresholds and added the negation override and the
causal rule after seeing errors on the calibration half, and one of the changes was also motivated by a check-half pair, so the
check half is **not clean held-out**. It shows the approach is worth promoting to opt-in; it is not a certified error rate. The
remaining false reject is a population word ("patients") that the claim introduces and the evidence lacks.

Operational properties: the model loads from a pinned local directory (`configs/models.verifier.lock.json`, fetched with
`python -m evidence_search.models_cmd fetch --lock configs/models.verifier.lock.json`), nothing is downloaded at request time,
scores are cached per (evidence, claim) pair, and **a missing or broken model fails closed** (`verification_unavailable`, no claim
shown). There is deliberately no silent fall-back to the heuristic.

## 2. Generation

Failure modes seen earlier with Qwen2.5 3B on real abstracts were interface fragility: a real quote attributed to the wrong passage
id, a free-form quote that was not word for word, and cited sentences that did not state the claim. `answer-prompt-3`
(`EVIDENCE_GENERATOR_CITATIONS=sentence`) numbers the evidence sentences and has the model cite numbers. The server maps a number
to its exact span, so those two failure classes cannot occur; an unknown number is rejected and counted, never corrected.
`EVIDENCE_GENERATOR_JSON_SCHEMA=1` adds constrained decoding on servers that support it.

Same protocol as [local_llm_experiment.md](local_llm_experiment.md) (1 warm-up and 3 measured repetitions, 81 in-scope attempts):

| Config | verifier | correct | answered | false abstain | wrong answer on unanswerable | outages | p50 / p95 ms |
|---|---|---|---|---|---|---|---|
| A extractive | heuristic | 19/19 | 19 | 0 | 0 | 0/81 | 1 / 1 |
| B extractive | NLI tolerant | 19/19 | 19 | 0 | 0 | 0/81 | 1 / 1 |
| C Qwen, quote citations, prompt-2 | heuristic | 11/19 | 12 | 7 | 0 | 0/81 | 1273 / 2326 |
| D Qwen, sentence handles | heuristic | 12/19 | 12 | 7 | 0 | 0/81 | 726 / 1410 |
| E Qwen, sentence handles + JSON schema | heuristic | 12/19 | 12 | 7 | 0 | 0/81 | 290 / 876 |
| F Qwen, sentence handles | NLI tolerant | 12/19 | 12 | 7 | 0 | 0/81 | 549 / 1165 |
| G Qwen, sentence handles + JSON schema | NLI tolerant | 12/19 | 12 | 7 | 0 | 0/81 | 292 / 950 |

Reading it honestly:

- **Latency improved a lot** (p50 1273 to 290 ms) because the output is shorter and schema-constrained.
- **Correctness did not meaningfully change.** 11 to 12 is inside run-to-run variation (the earlier published run of the C
  configuration scored 14/19). The regression suite shows no violations in any configuration, and no unanswerable question was ever
  answered.
- **All seven misses are the same thing: the model proposed zero claims** (`proposed_claims` is 0 for every one). The citation and
  verification layers are not the bottleneck, which is why swapping the verifier changed nothing for Qwen. This is model
  capacity. Only a 3B model was available locally, and a hosted or larger model was not tried (it needs a key and an explicit
  decision to send corpus text off the machine). **This gap is therefore not closed.**
- The independent NLI judge scored all 12 released Qwen claims as faithful (`ragmetrics_qwen_sentence.json`).

Because the harness is sound and the model is the limit, the engineering answer is graceful degradation:
`fallback_on_abstain: true` on a `generated` request runs the extractive answer, with the same checks, when the generator finds no
supported claim. It is labelled `mode: extractive_fallback`, `reason: generator_abstained`, and says it is not generated text. An
unanswerable question stays abstained. A single flag selects it; it is off by default.

## 3. Evaluation

`python -m evidence_search.rag.ragmetrics` reports, per configuration: context recall, context precision (average precision over the
offered passages), faithfulness (released claims entailed by their cited text, judged by the NLI model), answer relevancy (MiniLM
cosine of question and claim), citation precision and recall. Faithfulness is undefined, not 1.0, when nothing was released, and
the report marks it **not independent** when the verifier under test is also NLI.

On this development set both extractive and Qwen score 1.0 on the context and citation metrics and on faithfulness. That is a
finding about the set, not about the system: it is too easy to discriminate. The reviewed-set, held-out path
(`evalrun --reviewed-set`, `import-reviewed`, the blind-review packet) already exists. **What is missing is people**: independent
reviewers rating answers and a held-out question set not written by the author. Code cannot supply that, and I did not fabricate it.

## 4. Chunking and passage selection (opt-in, unmeasured)

`split_document(overlap=n)` starts each passage n sentences early so a statement straddling a boundary is whole in one passage;
spans remain exact character offsets and `overlap=0` reproduces the old split. `build_passage_map(relevance=..., mmr_lambda=...)`
accepts a cross-encoder relevance function (`rag/select.py`) and maximal marginal relevance so the passage budget buys coverage and
not near-duplicates. In the API: `EVIDENCE_PASSAGE_SELECTION=cross-encoder`, `EVIDENCE_PASSAGE_MMR=0.7`,
`EVIDENCE_PASSAGE_OVERLAP=1`; the response reports `retrieval.passage_selection` (it says `lexical` when no reranker is loaded).
These are **not measured**: the answer corpus has about one passage per abstract, so there is nothing for them to improve. They
exist, are covered by unit tests, and should be measured on a corpus with longer documents before anyone enables them.

## 5. Query side

- **Follow-ups.** `history` (up to 4 earlier questions, additive field on `/v1/answer`) turns "what about older adults?" into a
  standalone retrieval query. Rules by default; when a generator provider is configured, a follow-up is rewritten by that model through
  the same endpoint (it counts against the token ceiling), and its output is untrusted (one line, bounded, no URLs, must share a content term with the question) with
  fallback to the rules on any failure. A personal-medical turn anywhere in the history keeps the follow-up out of scope. The
  rewritten query only changes which documents are retrieved; claims are still checked against passages.
- **Multi-query.** Measured on all 121 SciFact validation queries, BM25 against BM25 plus two LLM paraphrases fused with RRF:
  nDCG@10 0.7084 to 0.7153, Recall@100 unchanged, 22 queries better and 17 worse, about 0.75 s extra per query. That is noise for
  the cost, so it stays **off** (`EVIDENCE_MULTI_QUERY=0`) and is not recommended with this model.
- **HyDE** is not implemented: a 3B model invents terms and nothing measured supports it.

## 6. Streaming

`POST /v1/answer/stream` returns server-sent events: `status`, `retrieval` (the offered sources, as soon as they are chosen),
one `claim` event per verified claim, `disagreement` events, then `done` (status, mode, timings, guardrail counts). A blocked or
declined request ends with `blocked` or a `done` carrying the status. Generated text is **never streamed token by token**: a claim
is shown only after it has passed the citation and support checks, so streaming raw model tokens would show unchecked text. The
browser UI does not use this endpoint yet.

## 7. What this does not establish

- That generation helps. Extractive still wins on every measured quality figure, and the live model's misses are a capacity limit.
- Any error rate on real questions. The verifier pairs and the answer set are author-written; thresholds were chosen on the same
  small data they are reported on.
- That the optional retrieval-side features help; they are unmeasured or measured as no gain.
- Item 8 of the review: one training seed, a small clustered validation split, the official test set inspected once, no deployment.

## Configuration reference (all optional, all default off)

| Variable | Values | Effect |
|---|---|---|
| `EVIDENCE_VERIFIER` | `heuristic` (default), `nli`, `nli-tolerant` | support check used for every claim; an unknown value refuses to start |
| `EVIDENCE_NLI_DIR` | path (default `models/nli-deberta-v3-xsmall`) | pinned NLI weights |
| `EVIDENCE_GENERATOR_CITATIONS` | `quote` (default), `sentence` | citation interface; `sentence` selects `answer-prompt-3` |
| `EVIDENCE_GENERATOR_JSON_SCHEMA` | `1` | constrained decoding where the server supports it |
| `EVIDENCE_MULTI_QUERY` | 0 to 3 | LLM paraphrases fused with RRF (measured: no gain) |
| `EVIDENCE_PASSAGE_SELECTION` | `lexical` (default), `cross-encoder` | passage relevance signal |
| `EVIDENCE_PASSAGE_MMR` | 0 to 1 | maximal marginal relevance weight |
| `EVIDENCE_PASSAGE_OVERLAP` | 0 to 2 | sentences shared between consecutive passages |

Request fields on `/v1/answer` and `/v1/answer/stream`: `history` (list of earlier questions) and `fallback_on_abstain` (bool).

## Reproduce

```powershell
python -m evidence_search.models_cmd fetch --lock configs/models.verifier.lock.json
python -m evidence_search.rag.verifier_eval --json verifier_eval.json
$env:EVIDENCE_GENERATOR_URL = "http://127.0.0.1:11434/v1/chat/completions"
$env:EVIDENCE_GENERATOR_MODEL = "qwen2.5:3b-instruct"
$env:EVIDENCE_GENERATOR_TIMEOUT_S = "180"
$env:EVIDENCE_GENERATOR_CITATIONS = "sentence"
$env:EVIDENCE_GENERATOR_PROMPT = "answer-prompt-3"
$env:EVIDENCE_GENERATOR_JSON_SCHEMA = "1"
$env:HF_HUB_OFFLINE = "1"
python -m evidence_search.rag.evalrun run --generator provider --verifier nli-tolerant --cache off --tag sentence-nli --warmup 1 --repeat 3
python -m evidence_search.rag.ragmetrics --generator provider --verifier heuristic
python -m evidence_search.rag.query_eval --json multi_query_eval.json
```
