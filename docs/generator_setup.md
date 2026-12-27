# Real generator: what this machine can run and how to connect one

> **Historical record.** This page describes the state before the local-model run. The current measured status is in
> [local_llm_experiment.md](local_llm_experiment.md) and [pr6_audit_response.md](pr6_audit_response.md); numbers below are not updated.

Nothing in this repository calls a model unless you configure one. Nothing has been downloaded for this document.

## This machine (measured with the OS, not assumed)

| Resource | Value |
|---|---|
| CPU | Intel i5-11260H, 6 cores / 12 threads |
| RAM | 15.7 GB |
| GPU | NVIDIA GTX 1650 Max-Q, 4 GB class (integrated Intel UHD also present) |
| Free disk on C: | about 68 GB |
| Local LLM runtime | none found (no ollama, llama.cpp, LM Studio; no `.gguf` files) |
| Local models | only the retrieval models (MiniLM encoder, MS MARCO cross-encoder, bge-small ONNX) |

## Recommendation

**Qwen2.5-3B-Instruct, 4-bit GGUF (about 2 GB), served by Ollama or llama.cpp's `llama-server`** on the loopback interface.
Reasons: it fits in 4 GB of VRAM (or runs on CPU within 15.7 GB), follows JSON instructions better than most models of its size,
and a 7B model at 4-bit (about 4.7 GB) would not fit the GPU. If it is too slow on CPU, try Qwen2.5-1.5B-Instruct (about 1 GB);
expect weaker instruction following, which the guardrails will show as more withheld claims. These are my recommendations from
model size arithmetic, not measurements on this machine: **no speed or quality figure exists until you run it**.

## Connect it (Windows PowerShell; needs your approval because it downloads about 2 GB)

```powershell
winget install Ollama.Ollama            # package id not verified here; the installer at ollama.com also works
ollama pull qwen2.5:3b-instruct
$env:EVIDENCE_GENERATOR_URL   = "http://127.0.0.1:11434/v1/chat/completions"
$env:EVIDENCE_GENERATOR_MODEL = "qwen2.5:3b-instruct"
$env:EVIDENCE_GENERATOR_JSON_MODE = "1"   # asks the server for JSON-only output (optional)
$env:EVIDENCE_TOKEN_CEILING = "200000"    # hard cap on tokens for this process (recommended)
$env:EVIDENCE_GENERATOR_PROMPT = "answer-prompt-2"   # the prompt measured in docs/local_llm_experiment.md; the default is answer-prompt-1
$env:EVIDENCE_GENERATOR_TIMEOUT_S = "180"            # a cold model load took 16-156 s here; see "cold versus warm" in that page
.\.venv\Scripts\python -m evidence_search.rag.evalrun doctor
```

`doctor` prints `canary_ok: true` only if the model returned valid cited JSON for a known passage. Then, in order:

```powershell
# 1. Same cases and the same retrieved passages as the extractive baseline (development set)
$env:EVIDENCE_GENERATOR_PROMPT = "answer-prompt-2"
.\.venv\Scripts\python -m evidence_search.rag.evalrun run --generator provider --tag qwen25-3b --repeat 3 --warmup 1
# 2. Compare with the extractive candidate run (the comparator refuses runs with different evidence)
.\.venv\Scripts\python -m evidence_search.rag.compare --baseline <extractive run dir> --candidate <provider run dir> --save
# 3. The held-out run, once reviewers have produced a reviewed file (see docs/answer_evaluation.md)
.\.venv\Scripts\python -m evidence_search.rag.evalrun run --generator provider --reviewed-set evals\answer\reviewed.jsonl `
    --corpus evals\answer\corpus.jsonl --manifest evals\answer\reviewed_manifest.json --split heldout --tag qwen25-3b-heldout
```

A non-loopback endpoint additionally needs `EVIDENCE_ALLOW_EXTERNAL_GENERATOR=1`, and a hosted API needs your approval for cost
and for sending passage text off the machine.

## What the report measures per run

correct answers, claim-citation support, correct and false abstentions, proposed vs released claims (an automatic faithfulness
proxy), invalid references, suppressed unsupported claims, provider failures counted in every denominator, p50/p95 latency per
stage, input/output/cached tokens (`null` when the server reports none, never zero), and cumulative tokens across repetitions.
Prompt-cache hits are reported only if the server returns `prompt_tokens_details.cached_tokens`; otherwise the report says unknown.
Cost is not computed (a local model has no bill, and no hosted price is assumed).
