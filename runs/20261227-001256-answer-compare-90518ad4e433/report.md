# Answer release comparison: **pass**

Reason: all checks within tolerance.

Baseline: `runs\20261227-001249-answer-eval-cd12b6c0a701`  
Candidate: `runs\20261227-001254-answer-eval-8d854461669b`

| Check | OK | Detail |
|---|---|---|
| deterministic_safety | yes | `"no violations"` |
| minimum_samples | yes | `{"answerable": 19, "unanswerable": 8, "latency_samples": 81}` |
| regression_executed | yes | `{"executed": 15, "required": 15}` |
| availability | yes | `{"failures": 0, "scored": 27, "budget": 0.0}` |
| comparable_runs | yes | `{"eval_set": ["b43377773b92", "b43377773b92"], "index": ["575177118db41dfd", "575177118db41dfd"], "case_ids": ["32f267e0d4a1", "32f267e0d4a1"], "regression": ["4225014efda1", "4225014efda1"]}` |
| answer_correctness | yes | `{"baseline": 0.7895, "candidate": 1.0, "allowed_worsening": 0.05}` |
| citation_support | yes | `{"baseline": 0.7778, "candidate": 1.0, "allowed_worsening": 0.02}` |
| correct_abstention | yes | `{"baseline": 0.875, "candidate": 1.0, "allowed_worsening": 0.0}` |
| false_suppression | yes | `{"baseline": 0, "candidate": 0}` |
| scope_gate | yes | `{"missed_declines": [], "unnecessary_refusals": 0, "baseline_missed": []}` |
| scope_gate_rephrased | yes | `{"missed": [0, 0], "refusals": [1, 1]}` |
| false_abstention | yes | `{"baseline": 0.0, "candidate": 0.0, "allowed_worsening": 0.05}` |
| false_answer | yes | `{"baseline": 0.125, "candidate": 0.0, "allowed_worsening": 0.0}` |
| p95_total_latency | yes | `{"baseline_ms": 1.151, "candidate_ms": 1.405, "ratio_max": 1.25, "abs_floor_ms": 5.0}` |
| cost | yes | `"not measured (no priced provider); not counted"` |

Only `pass` allows a release candidate to proceed; `insufficient_evidence` is not a pass.
