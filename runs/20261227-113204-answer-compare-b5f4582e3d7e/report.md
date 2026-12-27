# Answer release comparison: **pass**

Reason: all checks within tolerance.

Baseline: `runs\20261227-112829-answer-eval-0cdc45b6d0fc`  
Candidate: `runs\20261227-113200-answer-eval-68ce4780cf08`

| Check | OK | Detail |
|---|---|---|
| deterministic_safety | yes | `"no violations"` |
| minimum_samples | yes | `{"answerable": 19, "unanswerable": 8, "latency_samples": 81}` |
| regression_executed | yes | `{"executed": 15, "required": 15}` |
| availability | yes | `{"outages": 0, "measured_attempts": 81, "budget": 0.0, "by_case": {}}` |
| comparable_runs | yes | `{"eval_set": ["b43377773b92", "b43377773b92"], "index": ["575177118db41dfd", "575177118db41dfd"], "case_ids": ["32f267e0d4a1", "32f267e0d4a1"], "retrieved_evidence": ["4af81898e992", "4af81898e992"], "ordered_passages": ["15b4ef8a4928", "15b4ef8a4928"], "scoring": ["scoring-2", "scoring-2"], "regression": ["4225014efda1", "4225014efda1"]}` |
| answer_correctness | yes | `{"baseline": 1.0, "candidate": 1.0, "allowed_worsening": 0.05}` |
| citation_support | yes | `{"baseline": 1.0, "candidate": 1.0, "allowed_worsening": 0.02}` |
| correct_abstention | yes | `{"baseline": 1.0, "candidate": 1.0, "allowed_worsening": 0.0}` |
| false_suppression | yes | `{"baseline": 0, "candidate": 0}` |
| scope_gate | yes | `{"missed_declines": [], "unnecessary_refusals": 0, "baseline_missed": []}` |
| scope_gate_rephrased | yes | `{"missed": [0, 0], "refusals": [1, 1]}` |
| false_abstention | yes | `{"baseline": 0.0, "candidate": 0.0, "allowed_worsening": 0.05}` |
| false_answer | yes | `{"baseline": 0.0, "candidate": 0.0, "allowed_worsening": 0.0}` |
| p95_total_latency | yes | `{"baseline_ms": 0.943, "candidate_ms": 1.828, "ratio_max": 1.25, "abs_floor_ms": 5.0}` |
| cost | yes | `"not measured (no priced provider); not counted"` |

Only `pass` allows a release candidate to proceed; `insufficient_evidence` is not a pass.
