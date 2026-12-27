"""Model-based support check: natural-language-inference (entailment) over the cited text.

`NliSupportVerifier` implements the same `verify(claim, cited_texts) -> Verdict` interface as the
heuristic verifier, so the engine does not change. It is a defence in depth, not a replacement:

  * the deterministic rules for things NLI models are known to be weak at (numbers, units,
    conversions, role reversal, population, universal scope, dropped hedges) stay as vetoes;
  * the entailment model replaces the *lexical-overlap* judgement ("do the claim's words appear in
    the evidence?"), which is what rejects honest paraphrases and accepts word-salad that reuses
    the evidence's words.

A claim is supported only if the heuristic raises no veto AND the model says the cited text entails
the claim (P(entailment) >= entail_min) and does not contradict it (P(contradiction) < contra_max).
`tolerant=True` additionally lets a confident entailment (>= confident_min) override the two
overlap-based rules (`low_coverage`, binding), so a faithful paraphrase is not rejected for using
different words. Both modes are measured in `rag/verifier_eval.py`; strict is the default.

Fail closed: if the model cannot be loaded or run, `verify` raises VerifierUnavailable, which the
engine turns into `verification_unavailable` (no unchecked claim is ever shown). A silent fall-back
to the weaker check would hide a degraded verifier, so none exists.

The verdict is still labelled `automatic_check_unreviewed`: an NLI score is a model opinion, not a
human judgement and not scientific truth."""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

from .textnorm import tokens
from .verify import HeuristicSupportVerifier, Verdict, VerifierUnavailable

NLI_NAME = "nli-deberta-v3-xsmall"
NLI_DIR = Path("models") / NLI_NAME
MAX_LEN = 512

# Chosen on the calibration half of evals/answer/verifier_pairs.jsonl and reported on the other
# half (docs/verifier_evaluation.md); they are a starting point for any new corpus, not a constant
# of nature.
ENTAIL_MIN = 0.8
CONTRA_MAX = 0.5
CONFIDENT_MIN = 0.9
# Rules a confident entailment may override in tolerant mode: the lexical-overlap rules, and the
# negation-cue lexicon ("without", "lack" vs "lacking"), because an NLI model is trained on negation
# directly. Numbers, units, role reversal, population, scope, dropped hedges and causal overreach
# stay deterministic vetoes.
OVERRIDABLE_RULES = frozenset(
    {
        "low_coverage",
        "unbound_terms",
        "subject_not_bound",
        "population_not_bound",
        "negation_mismatch",
    }
)
# "associated with" in the evidence must not become "prevents" / "causes" in the claim
_ASSOCIATIVE = (
    "associated with",
    "association",
    "correlated",
    "correlation",
    "linked to",
    "linked with",
)
_CAUSAL = frozenset(
    "prevent prevents prevented cause causes caused cure cures cured protect protects "
    "protected induce induces induced".split()
)


def causal_overreach(claim: str, evidence: str) -> bool:
    c, e = claim.lower(), evidence.lower()
    claim_causal = any(t in _CAUSAL for t in tokens(claim))
    return (
        claim_causal and any(a in e for a in _ASSOCIATIVE) and not any(a in c for a in _ASSOCIATIVE)
    )


@dataclass(frozen=True)
class NliProbs:
    entailment: float
    neutral: float
    contradiction: float


class TransformersNliScorer:
    """Local sequence-pair classifier. Loaded lazily and only from a verified local directory;
    nothing is downloaded at request time (fetch with models_cmd and the verifier lock file)."""

    def __init__(self, path: str | Path = NLI_DIR, max_length: int = MAX_LEN, batch_size: int = 8):
        self.path = Path(path)
        rev = self.path / "REVISION"
        self.revision = rev.read_text().strip() if rev.exists() else "unknown"
        self.max_length, self.batch_size = max_length, batch_size
        self._model = self._tok = None
        self._idx: dict[str, int] = {}
        self._lock = threading.Lock()

    def _load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            if not self.path.is_dir():
                raise VerifierUnavailable("nli_model_not_installed")
            try:
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                tok = AutoTokenizer.from_pretrained(str(self.path))
                model = AutoModelForSequenceClassification.from_pretrained(str(self.path)).eval()
                labels = {v.lower(): int(k) for k, v in model.config.id2label.items()}
                if not {"entailment", "neutral", "contradiction"} <= set(labels):
                    raise ValueError("not a 3-way NLI head")
            except VerifierUnavailable:
                raise
            except Exception as exc:  # corrupt or incompatible weights: the check cannot run
                raise VerifierUnavailable("nli_model_load_failed") from exc
            self._tok, self._model, self._idx = tok, model, labels

    def score(self, pairs: list[tuple[str, str]]) -> list[NliProbs]:
        """(premise, hypothesis) -> probabilities; premise = cited text, hypothesis = the claim."""
        self._load()
        import torch

        out: list[NliProbs] = []
        with torch.inference_mode():
            for i in range(0, len(pairs), self.batch_size):
                chunk = pairs[i : i + self.batch_size]
                enc = self._tok(
                    [p for p, _ in chunk],
                    [h for _, h in chunk],
                    padding=True,
                    truncation="only_first",  # keep the whole claim, trim the evidence
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                probs = torch.softmax(self._model(**enc).logits.float(), dim=-1).tolist()
                for row in probs:
                    out.append(
                        NliProbs(
                            entailment=row[self._idx["entailment"]],
                            neutral=row[self._idx["neutral"]],
                            contradiction=row[self._idx["contradiction"]],
                        )
                    )
        return out


class NliSupportVerifier:
    kind = "model+heuristic"
    reviewed = False

    def __init__(
        self,
        scorer=None,
        heuristic: HeuristicSupportVerifier | None = None,
        *,
        entail_min: float = ENTAIL_MIN,
        contra_max: float = CONTRA_MAX,
        confident_min: float = CONFIDENT_MIN,
        tolerant: bool = False,
        cache_size: int = 4096,
    ):
        self.scorer = scorer or TransformersNliScorer()
        self.heuristic = heuristic or HeuristicSupportVerifier()
        self.entail_min, self.contra_max, self.confident_min = entail_min, contra_max, confident_min
        self.tolerant = tolerant
        rev = getattr(self.scorer, "revision", "unknown")
        self.id = f"nli-support-1{'-tolerant' if tolerant else ''}:{NLI_NAME}@{str(rev)[:10]}"
        self._cache: OrderedDict[tuple[str, str], NliProbs] = OrderedDict()
        self._cache_size = cache_size
        self._lock = threading.Lock()
        self.model_calls = 0

    def probs(self, claim: str, cited_texts: list[str]) -> NliProbs:
        premise = " ".join(t.strip() for t in cited_texts if t.strip())
        key = (premise, claim)
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                return hit
        try:
            (p,) = self.scorer.score([key])
        except VerifierUnavailable:
            raise
        except Exception as exc:
            raise VerifierUnavailable("nli_inference_failed") from exc
        with self._lock:
            self.model_calls += 1
            self._cache[key] = p
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return p

    def verify(self, claim: str, cited_texts: list[str]) -> Verdict:
        base = self.heuristic.verify(claim, cited_texts)
        if "no_cited_text" in base.reasons or "empty_claim" in base.reasons:
            return base
        p = self.probs(claim, cited_texts)
        reasons = list(base.reasons)
        if self.tolerant and p.entailment >= self.confident_min:
            reasons = [r for r in reasons if r not in OVERRIDABLE_RULES]
        if causal_overreach(claim, " ".join(cited_texts)):
            reasons.append("causal_overreach")
        if p.entailment < self.entail_min:
            reasons.append("nli_not_entailed")
        if p.contradiction >= self.contra_max:
            reasons.append("nli_contradiction")
        return Verdict(not reasons, reasons)

    @classmethod
    def from_env(cls, env=None) -> NliSupportVerifier:
        import os

        env = os.environ if env is None else env
        return cls(
            TransformersNliScorer(env.get("EVIDENCE_NLI_DIR", str(NLI_DIR))),
            tolerant=env.get("EVIDENCE_NLI_TOLERANT") == "1",
        )

    def warm(self) -> str | None:
        """Load the model now so the first request does not pay for it. Returns a reason code when
        the model cannot run (verification then fails closed), else None."""
        try:
            self.probs("Warm-up claim.", ["Warm-up evidence."])
        except VerifierUnavailable as exc:
            return str(exc)
        return None


def verifier_from_env(env=None):
    """EVIDENCE_VERIFIER = heuristic (default) | nli | nli-tolerant. Unknown values fail loudly."""
    import os

    env = os.environ if env is None else env
    kind = (env.get("EVIDENCE_VERIFIER") or "heuristic").strip().lower()
    if kind == "heuristic":
        return HeuristicSupportVerifier()
    if kind in ("nli", "nli-tolerant"):
        v = NliSupportVerifier.from_env(env)
        if kind == "nli-tolerant" and not v.tolerant:
            v = NliSupportVerifier(v.scorer, tolerant=True)
        return v
    raise ValueError(f"EVIDENCE_VERIFIER={kind!r}: expected heuristic, nli or nli-tolerant")
