# Support rubric: does the cited passage support the claim?

Two different questions are kept apart:

1. **Source integrity.** Is the quoted text really in the stored abstract, in this request's passage list, from this snapshot?
   Checked exactly (`rag/engine.py::_resolve_claim`): passage id offered in this request, snapshot id equal, quote is a substring of
   the stored passage, passage still equals `doc.text[start:end]`.
2. **Semantic support.** A real quotation can contradict the claim. A claim is *supported* only if every item below holds against
   the text it cites (`rag/verify.py::HeuristicSupportVerifier`, id `heuristic-support-1`):

| # | Item | Fails when |
|---|---|---|
| R1 | Coverage | fewer than 60% of the claim's content words (stemmed, stop words and negation cues removed) appear in the cited text |
| R2 | Numbers | a number in the claim is not in the cited text (5000 vs 500, 5 vs 15) |
| R3 | Negation | the claim is negated and the best-matching cited sentence is not, or the reverse ("did not change" vs "changed") |
| R4 | Direction | the claim and the best-matching sentence move opposite ways (increase/decrease, higher/lower, improved/worsened ...) |
| R5 | Population and scope | the claim names a population (mice, children, women ...) the cited text does not, or uses universal wording (all, always, everyone) the text does not |

A claim failing any item is **suppressed**. If nothing defensible remains the answer is `insufficient_evidence`. If suppressing a
claim could change the meaning of a conflicting partner, the partner is withheld too and the survivors are re-checked.

Limits (stated so nobody over-reads a pass): the rubric is lexical. It does not understand paraphrase, quantifier scope, causal
direction beyond the listed words, or study design, and "supported" means "the abstract says this", not "this is true". The verdict
label is `automatic_check_unreviewed`. A model-based verifier would plug into the same `verify(claim, cited_texts)` interface but
would need its own agreement study with human reviewers before being relied on; none has been run.

## Added checks (local-LLM round)

| # | Item | Fails when |
|---|---|---|
| R2 (revised) | Quantities | a measured number differs in value, unit (after exact conversions such as 48 hours = 2 days), percent vs percentage points, the thing counted (200 patients is not 200 clinics) or the outcome it measures |
| R4b | Role reversal | "A outperformed B" is claimed as "B outperformed A" (same relation word, sides swapped; needs distinct entity words, otherwise the check does not decide) |
| R4c | Dropped qualifier | the evidence sentence is hedged or rejects the statement (may, might, suggests, whether, hypothesis, rejected, refuted, disproved, claimed) and the claim states it as fact |
| R4d | Single-sentence binding | no ONE cited sentence contains the claim's subject and outcome, whose verb is governed by that subject, with the population word nearest the outcome being one the claim names (`unbound_terms`, `subject_not_bound`, `population_not_bound`, `unbound_claim`); the union of several sources is never enough. Causal verbs (make, cause, lead, result, produce, trigger, induce) count as one relation. A claim that is verbatim in a cited sentence passes this rule only |
| E1 | Enclosing sentence | a short quote supports the claim but the complete sentence around it does not (e.g. "There was no evidence that ...") |
| E2 | Citation relevance | a cited passage neither supports the claim by itself nor is needed for it: it is removed from the claim |
| E3 | On the question | a claim shares no content word with the question (instruction text echoed from a passage) |
