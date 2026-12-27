# 90-second demo path

Two paths. Everything shown is a genuine capture or a live run; the one simulated failure is labelled as such.

## A. Offline, 20 seconds (no model, no network, invented fixture documents)

```powershell
.\.venv\Scripts\python -m evidence_search.demo
```
Shows, with request ids and per-stage timings: a supported answer whose sentence links to its exact source passage and character
range, an abstention (`insufficient_evidence`, passages listed instead), and a **simulated** verifier outage (a test double) where
no unchecked claim is released and `/v1/search` still returns 200. Captured output: [captured/demo_offline.txt](captured/demo_offline.txt).

## B. Browser, 90 seconds

```powershell
.\.venv\Scripts\python tasks.py serve            # fixture documents, BM25, extractive; open http://127.0.0.1:8000
```
| Seconds | Do | You see |
|---|---|---|
| 0-15 | Type "does dietary fiber intake increase gut microbiome diversity", press **Answer with sources** | an answer sentence with a [d08#p0] link |
| 15-30 | Click the link | the source passage is highlighted with the quoted range |
| 30-45 | Ask "does lunar gravity change origami folding" | "not enough evidence", the retrieved passages, no claim |
| 45-60 | Choose mode **Generated**, no fallback | `generator_unavailable` with the passages (no model is configured: the labelled failure) |
| 60-75 | Tick **allow extractive fallback**, ask again | the same answer, labelled `extractive_fallback` |
| 75-90 | Open `/metrics` | `es_answer_total{status=...}` counters, no question text |

With the real corpus (needs prepared artifacts, see [setup.md](setup.md)): `.\.venv\Scripts\python tasks.py serve-scifact`.
A capture of three original questions answered from the real SciFact abstracts, with each citation checked against the stored
abstract, is in [captured/scifact_answers.txt](captured/scifact_answers.txt): the aspirin answer is on-topic but cites a background sentence,
and the CBT answer is an introductory sentence, not an answer. That is the extractive limitation a real model is meant to be compared with.

## C. With a local LLM (after the prerequisites in [local_llm_experiment.md](local_llm_experiment.md))

Set the generator variables there, restart `tasks.py serve`, and use mode **Generated**. Recovery drill: stop the model service, ask
again (labelled `generator_unavailable`, search unaffected), restart it, and `POST /admin/generation {"action":"restore"}` runs the
canary before generation is re-enabled. A real capture (success, abstentions, a controlled outage and recovery) is in [captured/live_generated_demo.txt](captured/live_generated_demo.txt). On the real SciFact abstracts the 3B model produced no shown answer in 13 requests; on the invented demo fixture it answered a slow-wave-sleep question with a verbatim citation.
