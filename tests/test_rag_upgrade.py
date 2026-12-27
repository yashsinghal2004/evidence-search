"""RAG upgrade: model-based verifier, sentence-handle citations, passage selection, query-side
options, staged streaming, abstain fallback and component metrics. Offline and deterministic: the
NLI model is replaced by a scripted scorer except in the one real-weights test (skipped visibly)."""

from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from tests.test_answer import ask, make_app, pm_for

from evidence_search.rag import engine, generators, passages, query, ragmetrics, select
from evidence_search.rag.generators import GenOutput, ScriptedGenerator
from evidence_search.rag.nli import (
    NliProbs,
    NliSupportVerifier,
    causal_overreach,
    verifier_from_env,
)
from evidence_search.rag.verify import HeuristicSupportVerifier, VerifierUnavailable
from evidence_search.types import Document


class FakeScorer:
    """Scripted NLI scorer: returns the probabilities registered for a claim (default: neutral)."""

    revision = "fake0000000"

    def __init__(self, table=None, default=None):
        self.table, self.calls = table or {}, 0
        self.default = default or NliProbs(0.0, 1.0, 0.0)

    def score(self, pairs):
        self.calls += len(pairs)
        return [self.table.get(h, self.default) for _, h in pairs]


ENT = NliProbs(0.99, 0.01, 0.0)
CON = NliProbs(0.0, 0.0, 1.0)


# ------------------------------------------------------------------ NLI verifier
def test_nli_requires_entailment_and_keeps_deterministic_vetoes():
    v = NliSupportVerifier(FakeScorer({"Tea lowered blood pressure.": ENT}))
    assert v.verify(
        "Tea lowered blood pressure.", ["Tea lowered blood pressure in adults."]
    ).supported
    # an unentailed claim is rejected even though every word appears in the evidence
    r = v.verify("Blood pressure lowered tea.", ["Tea lowered blood pressure in adults."])
    assert not r.supported and "nli_not_entailed" in r.reasons
    # NLI says entailed, but the number check is deterministic and still vetoes
    v2 = NliSupportVerifier(FakeScorer({"Sodium cut lowered pressure by 15 mmHg.": ENT}))
    r = v2.verify(
        "Sodium cut lowered pressure by 15 mmHg.", ["Sodium cut lowered pressure by 5 mmHg."]
    )
    assert not r.supported and "number_mismatch" in r.reasons


def test_nli_contradiction_is_a_reason_of_its_own():
    v = NliSupportVerifier(FakeScorer({"Zinc shortened colds.": CON}))
    r = v.verify("Zinc shortened colds.", ["Zinc did not shorten colds."])
    assert "nli_contradiction" in r.reasons and not r.supported


def test_tolerant_mode_lets_confident_entailment_override_only_overlap_rules():
    claim, ev = (
        "Mice without gene X got tumours sooner.",
        ["Mice lacking gene X developed tumours earlier."],
    )
    h = HeuristicSupportVerifier().verify(claim, ev)
    assert not h.supported  # lexical rules reject the honest paraphrase
    scorer = FakeScorer({claim: ENT})
    assert not NliSupportVerifier(scorer).verify(claim, ev).supported  # strict keeps the veto
    assert NliSupportVerifier(scorer, tolerant=True).verify(claim, ev).supported
    # a number mismatch is never overridable, however confident the model is
    c2, e2 = "Drug A cut tumour size by 60%.", ["Drug A reduced tumour size by 30%."]
    assert not NliSupportVerifier(FakeScorer({c2: ENT}), tolerant=True).verify(c2, e2).supported


def test_causal_overreach_rule():
    assert causal_overreach(
        "Coffee prevents Parkinson's disease.", "Coffee was associated with lower risk."
    )
    assert not causal_overreach(
        "Coffee was associated with lower risk.", "Coffee was associated with lower risk."
    )
    assert not causal_overreach("Coffee prevents disease.", "Coffee prevented disease in a trial.")
    v = NliSupportVerifier(FakeScorer({"Coffee prevents Parkinson's disease.": ENT}))
    r = v.verify(
        "Coffee prevents Parkinson's disease.",
        ["Coffee intake was associated with lower Parkinson's risk."],
    )
    assert "causal_overreach" in r.reasons


def test_nli_scores_are_cached_and_failures_fail_closed():
    claim = "Tea lowered blood pressure."
    s = FakeScorer({claim: ENT})
    v = NliSupportVerifier(s)
    for _ in range(3):
        v.verify(claim, ["Tea lowered blood pressure in adults."])
    assert s.calls == 1  # the engine re-verifies the same pair many times; one model call

    class Broken:
        revision = "x"

        def score(self, pairs):
            raise RuntimeError("boom")

    with pytest.raises(VerifierUnavailable):
        NliSupportVerifier(Broken()).verify("claim words here", ["claim words here"])


def test_engine_reports_verification_unavailable_when_nli_model_is_missing(tmp_path):
    from evidence_search.rag.nli import TransformersNliScorer

    v = NliSupportVerifier(TransformersNliScorer(tmp_path / "absent"))
    assert v.warm() == "nli_model_not_installed"
    gen = ScriptedGenerator(
        {
            "claims": [
                {
                    "text": "Coffee increased alertness in healthy adults.",
                    "citations": [{"passage_id": "c1#p0"}],
                }
            ]
        }
    )
    resp = engine.compose(
        "does coffee increase alertness",
        pm_for("does coffee increase alertness", ["c1"]),
        gen,
        v,
        request_id="t",
        mode_label="test_double",
    )
    assert (
        resp.status == "verification_unavailable" and not resp.claims
    )  # nothing unchecked is shown


def test_verifier_selection_from_env():
    assert isinstance(verifier_from_env({}), HeuristicSupportVerifier)
    assert isinstance(verifier_from_env({"EVIDENCE_VERIFIER": "nli"}), NliSupportVerifier)
    assert verifier_from_env({"EVIDENCE_VERIFIER": "nli-tolerant"}).tolerant
    with pytest.raises(ValueError):
        verifier_from_env({"EVIDENCE_VERIFIER": "gpt"})


def test_verifier_eval_pairs_are_well_formed_and_heuristic_runs_without_a_model():
    from evidence_search.rag import verifier_eval

    pairs = verifier_eval.load_pairs()
    assert len(pairs) >= 30 and {p["split"] for p in pairs} == {"calibration", "check"}
    assert 0.3 < sum(p["supported"] for p in pairs) / len(pairs) < 0.7  # roughly balanced
    res = verifier_eval.evaluate(HeuristicSupportVerifier(), pairs)
    assert res["summary"]["all"]["n"] == len(pairs)


_NLI = Path("models/nli-deberta-v3-xsmall/model.safetensors")


@pytest.mark.realmodel
@pytest.mark.skipif(
    not _NLI.exists() and os.environ.get("REQUIRE_REAL_ARTIFACTS") != "1",
    reason=f"BLOCKED: NLI weights missing: {_NLI} (python -m evidence_search.models_cmd fetch "
    "--lock configs/models.verifier.lock.json)",
)
def test_real_nli_verifier_on_labelled_pairs():
    from evidence_search.rag import verifier_eval
    from evidence_search.rag.nli import TransformersNliScorer

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    pairs = verifier_eval.load_pairs()
    scorer = TransformersNliScorer()
    h = verifier_eval.evaluate(HeuristicSupportVerifier(), pairs)["summary"]["all"]
    t = verifier_eval.evaluate(NliSupportVerifier(scorer, tolerant=True), pairs)["summary"]["all"]
    # the safety-critical rate must not be worse than the heuristic's, and paraphrases must improve
    assert t["false_support_rate"] <= h["false_support_rate"]
    assert t["false_reject_rate"] < h["false_reject_rate"]


# ------------------------------------------------------------------ sentence-handle citations
TWO = [Document("s1", "Sleep", "Sleep improves memory. Naps help alertness. Noise harms sleep.")]


def test_numbered_sentences_and_claim_translation_use_exact_spans():
    pm = pm_for("sleep memory", ["s1"], TWO)
    nums = generators.numbered_sentences(pm)
    assert [n for n, _, _ in nums] == [1, 2, 3] and nums[1][2] == "Naps help alertness."
    (c,) = generators.sentence_claims([{"text": "Naps help alertness.", "evidence": [2]}], pm)
    cite = c["citations"][0]
    assert cite["passage_id"] == "s1#p0" and cite["quote"] == "Naps help alertness."
    # unknown / non-integer / bool handles become a foreign reference the engine rejects
    bad = generators.sentence_claims(
        [
            {"text": "x", "evidence": [99]},
            {"text": "y", "evidence": ["2"]},
            {"text": "z", "evidence": [True]},
        ],
        pm,
    )
    assert all(b["citations"][0]["passage_id"] == "evidence-ref-unknown" for b in bad)
    assert generators.sentence_claims([{"text": "x"}], pm)[0]["citations"] == []  # empty_citation


def test_sentence_style_resolves_through_the_engine_and_rejects_forged_handles():
    pm = pm_for("does sleep improve memory", ["s1"], TWO)
    ok = generators.sentence_claims([{"text": "Sleep improves memory.", "evidence": [1]}], pm)
    forged = generators.sentence_claims([{"text": "Sleep improves memory.", "evidence": [42]}], pm)
    for claims, status, invalid in ((ok, "answered", 0), (forged, "insufficient_evidence", 1)):
        r = engine.compose(
            "does sleep improve memory",
            pm,
            ScriptedGenerator({"claims": claims}),
            HeuristicSupportVerifier(),
            request_id="t",
            mode_label="test_double",
        )
        assert r.status == status and r.guardrails["invalid_references"] == invalid


class _Echo(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.last = body
        out = json.dumps(
            {
                "choices": [{"message": {"content": json.dumps(self.server.reply)}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 5},
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


@pytest.fixture()
def echo():
    srv = HTTPServer(("127.0.0.1", 0), _Echo)
    srv.reply = {"claims": [], "conflicts": []}
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()


def test_provider_sends_numbered_evidence_and_maps_numbers_back(echo, monkeypatch):
    monkeypatch.delenv("EVIDENCE_GENERATOR_PROMPT", raising=False)
    g = generators.ProviderGenerator(
        f"http://127.0.0.1:{echo.server_port}/v1/chat", "m", citation_style="sentence"
    )
    assert g.prompt_version == "answer-prompt-3"
    pm = pm_for("sleep", ["s1"], TWO)
    echo.reply = {"claims": [{"text": "Noise harms sleep.", "evidence": [3]}], "conflicts": []}
    out = g.generate("does noise harm sleep", pm, generators.AttemptBudget(2))
    sent = json.loads(echo.last["messages"][1]["content"])
    assert [e["id"] for e in sent["evidence"]] == [1, 2, 3] and "passages" not in sent
    assert echo.last["messages"][0]["content"] == generators.SYSTEM_PROMPT_V3
    assert out.claims[0]["citations"][0]["quote"] == "Noise harms sleep."


def test_sentence_style_prompt_and_schema_options(monkeypatch):
    monkeypatch.delenv("EVIDENCE_GENERATOR_PROMPT", raising=False)
    assert (
        Path("prompts/answer-prompt-3.txt").read_text(encoding="utf-8").strip()
        == generators.SYSTEM_PROMPT_V3
    )
    with pytest.raises(generators.GeneratorUnavailable):
        generators.ProviderGenerator("http://127.0.0.1:1/x", "m", citation_style="free")
    monkeypatch.setenv("EVIDENCE_GENERATOR_PROMPT", "answer-prompt-2")  # style/prompt must agree
    with pytest.raises(generators.GeneratorUnavailable):
        generators.ProviderGenerator("http://127.0.0.1:1/x", "m", citation_style="sentence")
    monkeypatch.delenv("EVIDENCE_GENERATOR_PROMPT")
    monkeypatch.setenv("EVIDENCE_GENERATOR_JSON_SCHEMA", "1")
    g = generators.ProviderGenerator("http://127.0.0.1:1/x", "m", citation_style="sentence")
    rf = g.request_body("q", pm_for("sleep", ["s1"], TWO))["response_format"]
    assert rf["type"] == "json_schema"
    assert rf["json_schema"]["schema"]["properties"]["claims"]["items"]["required"] == [
        "text",
        "evidence",
    ]


def test_default_provider_behaviour_is_unchanged(monkeypatch):
    monkeypatch.delenv("EVIDENCE_GENERATOR_PROMPT", raising=False)
    monkeypatch.delenv("EVIDENCE_GENERATOR_JSON_SCHEMA", raising=False)
    g = generators.ProviderGenerator("http://127.0.0.1:1/x", "m")
    body = g.request_body("q", pm_for("sleep", ["s1"], TWO))
    assert g.citation_style == "quote" and g.prompt_version == "answer-prompt-1"
    assert (
        "passages" in json.loads(body["messages"][1]["content"]) and "response_format" not in body
    )


# ------------------------------------------------------------------ passage selection
LONG = Document(
    "L1",
    "Trial",
    "Aspirin lowered heart attack risk. The trial enrolled 900 adults. Follow-up lasted two years. "
    "Bleeding was more common with aspirin. Adherence was high. " * 6,
)


def test_defaults_reproduce_the_original_split_and_selection():
    a = passages.split_document(LONG, "s")
    assert a == passages.split_document(LONG, "s", 0, 0)
    pm = passages.build_passage_map("aspirin heart attack", ["L1"], {"L1": LONG}, "s")
    assert (
        pm.passages
        == passages.build_passage_map(
            "aspirin heart attack",
            ["L1"],
            {"L1": LONG},
            "s",
            mmr_lambda=None,
            overlap=0,
            relevance=None,
        ).passages
    )


def test_overlap_windows_are_exact_spans_and_share_sentences():
    plain = passages.split_document(LONG, "s")
    lapped = passages.split_document(LONG, "s", overlap=1)
    assert len(plain) == len(lapped) > 1 and lapped[0] == plain[0]
    for p in lapped:
        assert LONG.text[p.start : p.end] == p.text  # exact character spans
    assert lapped[1].start < plain[1].start  # starts one sentence early
    assert lapped[1].start < lapped[0].end  # consecutive passages share a sentence


def test_mmr_trades_repetition_for_coverage():
    docs = {
        "a": Document("a", "T", "Aspirin lowers heart attack risk in adults."),
        "b": Document("b", "T", "Aspirin lowers heart attack risk in adults too."),
        "c": Document("c", "T", "Aspirin raises bleeding risk in older adults."),
    }
    q = "does aspirin lower heart attack risk and bleeding"
    plain = passages.build_passage_map(q, ["a", "b", "c"], docs, "s", max_passages=2)
    diverse = passages.build_passage_map(
        q, ["a", "b", "c"], docs, "s", max_passages=2, mmr_lambda=0.5
    )
    assert {p.doc_id for p in plain.passages} == {"a", "b"}
    assert {p.doc_id for p in diverse.passages} == {"a", "c"}


def test_relevance_callable_replaces_lexical_overlap_but_stays_exact():
    docs = {"a": Document("a", "T", "Alpha beta."), "b": Document("b", "T", "Gamma delta.")}
    pick_b = lambda q, ps: [1.0 if p.doc_id == "b" else 0.0 for p in ps]  # noqa: E731
    pm = passages.build_passage_map(
        "alpha beta", ["a", "b"], docs, "s", max_passages=1, relevance=pick_b
    )
    assert [p.doc_id for p in pm.passages] == ["b"] and pm.intact(pm.passages[0])


def test_cross_encoder_adapter_scores_passages():
    class CE:
        def score(self, q, docs):
            return [float(len(d.text)) for d in docs]

    pm = pm_for("coffee alertness", ["c1", "c2"])
    scores = select.cross_encoder_relevance(CE())("q", pm.passages)
    assert scores == [float(len(p.text)) for p in pm.passages]


# ------------------------------------------------------------------ query side
def test_followup_detection_and_rule_condensation():
    assert query.is_followup("what about older adults?") and query.is_followup(
        "does it work in mice"
    )
    assert not query.is_followup("does melatonin shorten sleep onset in adults with insomnia")
    h = ["does melatonin shorten sleep onset"]
    assert query.condense_rule("what about older adults?", h).startswith(
        "does melatonin shorten sleep onset"
    )
    q = "does coffee increase alertness in adults"
    assert (
        query.condense_rule(q, h) == q
        and query.condense_rule("what about it", []) == "what about it"
    )


def test_rewriter_output_is_untrusted_and_failures_fall_back_to_rules():
    q, h = "what about older adults?", ["does melatonin shorten sleep onset"]

    class R:
        def __init__(self, out=None, boom=False):
            self.out, self.boom = out, boom

        def complete(self, system, user):
            if self.boom:
                raise TimeoutError
            return self.out

    assert query.condense(q, h, R("melatonin sleep onset in older adults"))[1] == "llm"
    for bad in (
        "see http://evil.example/x melatonin",
        "totally unrelated words here",
        "",
        "x" * 400,
    ):
        assert query.condense(q, h, R(bad))[1] == "rules"
    assert query.condense(q, h, R(boom=True))[1] == "rules"
    assert (
        query.condense("does melatonin shorten sleep onset in adults", h, R("anything"))[1]
        == "none"
    )  # not a follow-up


def test_variants_are_validated_deduplicated_and_bounded():
    class R:
        def complete(self, system, user):
            return (
                "1. coffee alertness trial\n- coffee alertness trial\nhttp://x.y coffee\n"
                "unrelated zzz\n* caffeine vigilance coffee"
            )

    out = query.variants("does coffee increase alertness", R(), 3)
    assert out == ["coffee alertness trial", "caffeine vigilance coffee"]
    assert query.variants("q", None, 3) == [] and query.variants("q", R(), 0) == []


def test_fuse_rankings_is_rrf_and_single_ranking_is_identity():
    assert query.fuse_rankings([["a", "b", "c"]], 2) == ["a", "b"]
    assert query.fuse_rankings([["a", "b"], ["b", "c"]], 3)[0] == "b"  # in both lists


# ------------------------------------------------------------------ API: history, fallback, stream
def test_history_resolves_a_followup_and_is_reported(monkeypatch):
    c = TestClient(make_app(monkeypatch))
    r = ask(c, "what about it in healthy adults", history=["does coffee increase alertness"])
    j = r.json()
    assert r.status_code == 200 and j["retrieval"]["query_method"] == "rules"
    assert j["status"] in ("answered", "conflicting_evidence") and j["claims"]
    # no history: behaviour and report are unchanged
    j0 = ask(c, "does coffee increase alertness").json()
    assert j0["retrieval"]["query_method"] == "none" and j0["retrieval"]["query_variants"] == 0


def test_history_cannot_smuggle_a_personal_medical_request(monkeypatch):
    c = TestClient(make_app(monkeypatch))
    j = ask(c, "does it help", history=["do I have diabetes if my blood sugar is high"]).json()
    assert j["status"] == "declined_out_of_scope"


def test_history_is_bounded():
    c = TestClient(make_app())
    assert ask(c, "q", history=["a"] * 5).status_code == 422
    assert ask(c, "q", history=["a" * 501]).status_code == 422


def test_abstaining_generator_falls_back_to_labelled_extractive_only_when_asked(monkeypatch):
    abstain = ScriptedGenerator({"claims": []})
    q = "does coffee increase alertness in healthy adults"
    off = ask(TestClient(make_app(monkeypatch, generator=abstain)), q, mode="generated").json()
    assert off["status"] == "insufficient_evidence" and off["mode"] != "extractive_fallback"
    on = ask(
        TestClient(make_app(monkeypatch, generator=ScriptedGenerator({"claims": []}))),
        q,
        mode="generated",
        fallback_on_abstain=True,
    ).json()
    assert on["mode"] == "extractive_fallback" and on["reason"] == "generator_abstained"
    assert on["claims"] and "not generated text" in on["message"]
    # an unanswerable question stays abstained: the extractive answer is checked the same way
    none = ask(
        TestClient(make_app(monkeypatch, generator=ScriptedGenerator({"claims": []}))),
        "does quantum entanglement cure insomnia",
        mode="generated",
        fallback_on_abstain=True,
    ).json()
    assert none["status"] == "insufficient_evidence" and not none["claims"]


def _events(resp):
    out, ev = [], None
    for line in resp.text.splitlines():
        if line.startswith("event: "):
            ev = line[7:]
        elif line.startswith("data: "):
            out.append((ev, json.loads(line[6:])))
    return out


def test_stream_sends_sources_first_then_verified_claims_then_done(monkeypatch):
    c = TestClient(make_app(monkeypatch))
    r = c.post(
        "/v1/answer/stream", json={"question": "does coffee increase alertness in healthy adults"}
    )
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    names = [e for e, _ in _events(r)]
    assert names[0] == "status" and names[1] == "retrieval" and names[-1] == "done"
    assert "claim" in names and names.index("retrieval") < names.index("claim")
    ev = dict(_events(r))
    assert ev["retrieval"]["sources"] and "claims" not in ev["done"]
    plain = ask(c, "does coffee increase alertness in healthy adults").json()
    assert [x["text"] for x in plain["claims"]] == [
        d["text"] for e, d in _events(r) if e == "claim"
    ]


def test_stream_reports_blocked_and_declined_requests(monkeypatch):
    c = TestClient(make_app(monkeypatch))
    r = c.post("/v1/answer/stream", json={"question": "   "})
    (blocked,) = [d for e, d in _events(r) if e == "blocked"]
    assert blocked["http_status"] == 422 and blocked["reason"] == "empty_question"
    r = c.post(
        "/v1/answer/stream", json={"question": "do I have diabetes if my blood sugar is high"}
    )
    assert _events(r)[-1][1]["status"] == "declined_out_of_scope"


def test_multi_query_without_a_rewriter_is_a_noop(monkeypatch):
    c = TestClient(make_app(monkeypatch, env={"EVIDENCE_MULTI_QUERY": 2}))
    j = ask(c, "does coffee increase alertness in healthy adults").json()
    assert j["retrieval"]["query_variants"] == 0 and j["claims"]


def test_passage_selection_options_are_reported_and_do_not_break_answers(monkeypatch):
    env = {
        "EVIDENCE_PASSAGE_SELECTION": "cross-encoder",
        "EVIDENCE_PASSAGE_MMR": "0.7",
        "EVIDENCE_PASSAGE_OVERLAP": "1",
    }
    j = ask(TestClient(make_app(monkeypatch, env=env)), "does coffee increase alertness").json()
    assert j["retrieval"]["passage_selection"] == "lexical"  # no reranker in this app: labelled
    assert j["claims"]


# ------------------------------------------------------------------ component metrics
def test_average_precision_and_case_scoring_with_a_scripted_judge():
    assert ragmetrics.average_precision(["g", "x", "g"], {"g"}) == pytest.approx((1 + 2 / 3) / 2)
    assert ragmetrics.average_precision(["x"], {"g"}) == 0.0

    class Judge:
        def probs(self, claim, quotes):
            return NliProbs(0.9 if "ok" in claim else 0.1, 0.0, 0.0)

    rec = {
        "id": "q",
        "status": "answered",
        "passage_ids_sent": ["g#p0", "x#p0"],
        "_private": {
            "question": "q",
            "claims": [
                {"text": "ok claim", "citations": [{"passage_id": "g#p0", "quote": "..."}]},
                {"text": "bad claim", "citations": [{"passage_id": "x#p0", "quote": "..."}]},
            ],
        },
    }
    s = ragmetrics.score_case(rec, {"supporting_doc_ids": ["g", "h"]}, Judge())
    assert s["context_recall"] == 0.5 and s["context_precision"] == 1.0
    assert (
        s["faithfulness"] == 0.5 and s["citation_precision"] == 0.5 and s["citation_recall"] == 0.5
    )
    empty = ragmetrics.score_case(
        {**rec, "_private": {"question": "q", "claims": []}}, {"supporting_doc_ids": ["g"]}, Judge()
    )
    assert "faithfulness" not in empty  # undefined, never reported as a perfect 1.0
    assert ragmetrics.aggregate([empty])["faithfulness"] == {"mean": None, "n": 0}


def test_gen_output_type_still_accepted_by_engine():
    assert GenOutput([]).claims == []
