# Answer release comparison: **pass**

Reason: all checks within tolerance.

Baseline: `runs\20261226-221914-answer-eval-52fc678a7690`  
Candidate: `runs\20261226-221921-answer-eval-e4687d5bda72`

| Check | OK | Detail |
|---|---|---|
| deterministic_safety | yes | `"no violations"` |
| minimum_samples | yes | `{"answerable": 19, "unanswerable": 8, "latency_samples": 27}` |
| comparable_runs | yes | `{"eval_set": ["3010a8d2c573", "3010a8d2c573"], "index": ["575177118db41dfd", "575177118db41dfd"]}` |
| answer_correctness | yes | `{"baseline": 0.7895, "candidate": 1.0, "allowed_worsening": 0.05}` |
| citation_support | yes | `{"baseline": 0.7778, "candidate": 1.0, "allowed_worsening": 0.02}` |
| false_abstention | yes | `{"baseline": 0.0, "candidate": 0.0, "allowed_worsening": 0.05}` |
| false_answer | yes | `{"baseline": 0.125, "candidate": 0.0, "allowed_worsening": 0.0}` |
| p95_total_latency | yes | `{"baseline_ms": 1.97, "candidate_ms": 1.616, "ratio_max": 1.25, "abs_floor_ms": 5.0}` |
| cost | yes | `"not measured (no priced provider); not counted"` |

Only `pass` allows a release candidate to proceed; `insufficient_evidence` is not a pass.
