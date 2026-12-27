"""Regression tests for the PR #6 audit (docs/pr6_audit_response.md).

Finding 2: the heuristic verifier let claims through whose subject, outcome, population or
assertion the cited text does not state. Each rejection has a paired valid control, because a
fix that only rejects more is not evidence of a better verifier."""

from __future__ import annotations

import pytest

from evidence_search.rag import engine, passages
from evidence_search.rag.generators import ScriptedGenerator
from evidence_search.rag.verify import HeuristicSupportVerifier
from evidence_search.types import Document

Q = "What effect did training have on memory?"


def run(docs, claims, q=Q):
    snap = passages.snapshot_id(docs)
    pm = passages.build_passage_map(q, [d.id for d in docs], {d.id: d for d in docs}, snap)
    gen = ScriptedGenerator({"claims": claims, "conflicts": []})
    return engine.compose(
        q, pm, gen, HeuristicSupportVerifier(), request_id="t", mode_label="test_double"
    )


def claim(text, *cites):
    return {"text": text, "citations": [{"passage_id": p, "quote": q} for p, q in cites]}


def doc(i, text, title="T"):
    return Document(i, title, text)


# ---- the four audit cases: each must be withheld
REJECT = [
    pytest.param(
        [doc("d1", "Sleep improved memory in adults.")],
        claim("Training improved memory in adults.", ("d1#p0", "improved memory in adults.")),
        id="subject_not_in_source",
    ),
    pytest.param(
        [doc("d1", "The hypothesis that training improved memory was rejected.")],
        claim("Training improved memory.", ("d1#p0", "training improved memory")),
        id="rejected_hypothesis",
    ),
    pytest.param(
        [doc("d1", "Training improved balance in children and memory in adults.")],
        claim("Training improved memory in children.", ("d1#p0", "memory in adults")),
        id="population_attached_to_wrong_outcome",
    ),
    pytest.param(
        [
            doc("d1", "Training improved balance in adults."),
            doc("d2", "Sleep improved memory in adults."),
        ],
        claim(
            "Training improved memory in adults.",
            ("d1#p0", "Training improved balance in adults."),
            ("d2#p0", "Sleep improved memory in adults."),
        ),
        id="subject_from_one_source_outcome_from_another",
    ),
]


@pytest.mark.parametrize("docs,c", REJECT)
def test_unsupported_claim_is_withheld(docs, c):
    r = run(docs, [c])
    assert not r.claims and r.status == "insufficient_evidence"


# ---- valid controls: the same shapes, with real support, must still be answered
ACCEPT = [
    pytest.param(
        [doc("d1", "Training improved memory in adults.")],
        claim("Training improved memory in adults.", ("d1#p0", "Training improved memory")),
        id="plain_support",
    ),
    pytest.param(
        [doc("d1", "Training improved balance in children and memory in adults.")],
        claim("Training improved memory in adults.", ("d1#p0", "memory in adults")),
        id="outcome_and_population_together",
    ),
    pytest.param(
        [doc("d1", "In adults, training improved memory over eight weeks.")],
        claim("Training improved memory in adults.", ("d1#p0", "training improved memory")),
        id="population_in_another_position",
    ),
    pytest.param(
        [
            doc("d1", "Training improved memory in adults."),
            doc("d2", "Training improved memory in adults aged 60 to 80."),
        ],
        claim(
            "Training improved memory in adults.",
            ("d1#p0", "Training improved memory in adults."),
            ("d2#p0", "Training improved memory in adults aged 60 to 80."),
        ),
        id="two_genuinely_supportive_citations",
    ),
]


@pytest.mark.parametrize("docs,c", ACCEPT)
def test_valid_control_is_still_answered(docs, c):
    r = run(docs, [c])
    assert r.status == "answered" and len(r.claims) == 1
    assert len(r.claims[0].citations) == len(c["citations"])


# ======================================================================================
# Finding 3: blinded-review validation (synthetic data only; no reviewer here is real)
# ======================================================================================
import json  # noqa: E402

from evidence_search.rag import blind_review as br  # noqa: E402

CL = [{"text": "c", "citations": [{"passage_id": "e01#p0", "quote": "x"}]}]
EV = [{"passage_id": "e01#p0", "text": "frozen evidence"}, {"passage_id": "e02#p0", "text": "more"}]


def _row(qid, status, claims, evidence=EV):
    return {
        "id": qid,
        "question": f"question {qid}",
        "status": status,
        "claims": claims,
        "evidence": evidence,
    }


def _jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return path


@pytest.fixture()
def pilot(tmp_path):
    """q1: both answer; q2: both abstain (evidence must still be shown); q3: out of scope."""
    rows = [
        _row("q1", "answered", CL),
        _row("q2", "insufficient_evidence", []),
        _row("q3", "declined_out_of_scope", [], evidence=[]),
    ]
    a, b = _jsonl(tmp_path / "a.jsonl", rows), _jsonl(tmp_path / "b.jsonl", rows)
    out = tmp_path / "private_review" / "p"
    br.make_packet(a, b, "evals/answer/corpus.jsonl", out, seed=1)
    return out


def _rated(pilot, reviewer="SYNTHETIC-1"):
    rows = [json.loads(x) for x in (pilot / "sheet.jsonl").read_text().splitlines()]
    key = json.loads((pilot / "key.json").read_text())
    for r in rows:
        n = key["claims"][r["id"]]
        r.update(
            claims_support_X=["supported"] * n["X"],
            claims_support_Y=["supported"] * n["Y"],
            citations_relevant_X=True if n["X"] else None,
            citations_relevant_Y=True if n["Y"] else None,
            omissions="",
            abstention="not_applicable",
            preferred="tie",
            reviewer_id=reviewer,
        )
    return rows


def test_abstaining_answers_still_show_the_frozen_evidence(pilot):
    sheet = {
        json.loads(x)["id"]: json.loads(x) for x in (pilot / "sheet.jsonl").read_text().splitlines()
    }
    assert [e["passage_id"] for e in sheet["q2"]["evidence"]] == ["e01#p0", "e02#p0"]
    assert sheet["q2"]["answer_X"]["claims"] == [] and sheet["q2"]["answer_Y"]["claims"] == []
    assert sheet["q3"]["scope_case"] is True and sheet["q3"]["evidence"] == []


def test_a_complete_rating_is_accepted_and_counts_scope_cases(pilot, tmp_path):
    f = _jsonl(tmp_path / "ok.jsonl", _rated(pilot))
    res = br.aggregate(pilot, [str(f)])
    assert res["questions"] == 3 and res["scope_cases_included"] == 1 and res["ratings"] == 3
    assert res["systems"]["system_a"]["claims"] + res["systems"]["system_b"]["claims"] == 2


def test_omitted_question_is_rejected(pilot, tmp_path):
    f = _jsonl(tmp_path / "short.jsonl", _rated(pilot)[:2])
    with pytest.raises(SystemExit, match="missing required"):
        br.aggregate(pilot, [str(f)])


def test_duplicate_question_is_rejected_not_counted_twice(pilot, tmp_path):
    rows = _rated(pilot)
    f = _jsonl(tmp_path / "dup.jsonl", [rows[0], rows[0], rows[1], rows[2]])
    with pytest.raises(SystemExit, match="more than once|already rated"):
        br.aggregate(pilot, [str(f)])


def test_second_file_from_same_reviewer_cannot_vote_again(pilot, tmp_path):
    f1 = _jsonl(tmp_path / "1.jsonl", _rated(pilot))
    f2 = _jsonl(tmp_path / "2.jsonl", _rated(pilot))
    with pytest.raises(SystemExit, match="already rated"):
        br.aggregate(pilot, [str(f1), str(f2)])


def test_empty_per_claim_ratings_for_a_nonempty_answer_are_rejected(pilot, tmp_path):
    rows = _rated(pilot)
    rows[0]["claims_support_X"], rows[0]["claims_support_Y"] = [], []
    f = _jsonl(tmp_path / "empty.jsonl", rows)
    with pytest.raises(SystemExit, match="exactly one rating per displayed claim"):
        br.aggregate(pilot, [str(f)])


def test_extra_ratings_and_wrong_citation_flag_for_empty_answers_are_rejected(pilot, tmp_path):
    rows = _rated(pilot)
    rows[1]["claims_support_X"] = ["supported"]  # q2 shows no claims
    rows[1]["citations_relevant_Y"] = True  # nothing to be relevant
    f = _jsonl(tmp_path / "extra.jsonl", rows)
    with pytest.raises(SystemExit) as e:
        br.aggregate(pilot, [str(f)])
    assert "exactly one rating" in str(e.value) and "must be null" in str(e.value)


def test_altering_the_displayed_answer_is_detected(pilot, tmp_path):
    rows = _rated(pilot)
    side = "answer_X" if rows[0]["answer_X"]["claims"] else "answer_Y"
    rows[0][side]["claims"] = rows[0][side]["claims"] + CL
    f = _jsonl(tmp_path / "alt.jsonl", rows)
    with pytest.raises(SystemExit, match="altered"):
        br.aggregate(pilot, [str(f)])


def test_synthetic_and_human_sheets_are_never_mixed(pilot, tmp_path):
    f1 = _jsonl(tmp_path / "s.jsonl", _rated(pilot, "SYNTHETIC-1"))
    f2 = _jsonl(tmp_path / "h.jsonl", _rated(pilot, "reviewer-01"))
    with pytest.raises(SystemExit, match="must not be aggregated together"):
        br.aggregate(pilot, [str(f1), str(f2)])


def test_minimum_reviewers_is_enforced(pilot, tmp_path):
    f = _jsonl(tmp_path / "one.jsonl", _rated(pilot, "reviewer-01"))
    with pytest.raises(SystemExit, match="at least 2"):
        br.aggregate(pilot, [str(f)], min_reviewers=2)


def test_runs_over_different_questions_or_evidence_cannot_be_packetised(tmp_path):
    base = [_row("q1", "answered", CL), _row("q2", "answered", CL)]
    a = _jsonl(tmp_path / "a.jsonl", base)
    out = tmp_path / "private_review" / "x"
    with pytest.raises(SystemExit, match="different questions"):
        br.make_packet(
            _jsonl(tmp_path / "b.jsonl", base[:1]), a, "evals/answer/corpus.jsonl", out, 1
        )
    other = [_row("q1", "answered", CL, evidence=EV[:1]), base[1]]
    with pytest.raises(SystemExit, match="different evidence"):
        br.make_packet(a, _jsonl(tmp_path / "c.jsonl", other), "evals/answer/corpus.jsonl", out, 1)
    dup = _jsonl(tmp_path / "d.jsonl", [base[0], base[0], base[1]])
    with pytest.raises(SystemExit, match="more than once"):
        br.make_packet(dup, a, "evals/answer/corpus.jsonl", out, 1)


def test_missing_frozen_evidence_is_an_error_not_a_blank_sheet(tmp_path):
    r = {"id": "q1", "question": "q", "status": "insufficient_evidence", "claims": []}
    a, b = _jsonl(tmp_path / "a.jsonl", [r]), _jsonl(tmp_path / "b.jsonl", [r])
    with pytest.raises(SystemExit, match="no frozen evidence"):
        br.make_packet(a, b, "evals/answer/corpus.jsonl", tmp_path / "private_review" / "n", 1)


def test_evalrun_private_answers_carry_evidence_and_out_of_scope_cases(tmp_path, monkeypatch):
    from evidence_search.rag import evalrun

    monkeypatch.setattr(evalrun, "RUNS_ROOT", tmp_path / "runs")
    priv = tmp_path / "private_review" / "answers"
    evalrun.cmd_run(
        type(
            "A",
            (),
            dict(
                generator="extractive",
                tag="p",
                cache="off",
                repeat=1,
                warmup=0,
                private_answers=str(priv),
            ),
        )
    )
    rows = [json.loads(x) for x in next(priv.glob("*.answers.jsonl")).read_text().splitlines()]
    assert len(rows) == 29  # 27 in scope + 2 out of scope: every case is accounted for
    scope = [r for r in rows if r["status"] == "declined_out_of_scope"]
    assert len(scope) == 2 and all(r["evidence"] == [] for r in scope)
    insc = [r for r in rows if r["status"] != "declined_out_of_scope"]
    assert all(r["evidence"] and {"passage_id", "text"} <= set(r["evidence"][0]) for r in insc)


# ======================================================================================
# Provider truncation (observed live: Qwen hit the 400-token cap on citation-heavy answers)
# ======================================================================================
import threading  # noqa: E402
from http.server import BaseHTTPRequestHandler, HTTPServer  # noqa: E402

from evidence_search.rag import generators  # noqa: E402
from evidence_search.rag.limits import TokenCeiling  # noqa: E402


class _Reply(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        out = json.dumps(self.server.reply).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


@pytest.fixture()
def replying():
    srv = HTTPServer(("127.0.0.1", 0), _Reply)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()


def _provider(srv):
    g = generators.ProviderGenerator(f"http://127.0.0.1:{srv.server_port}/v1/chat", "m")
    g.ceiling = TokenCeiling(10_000)
    pm = passages.build_passage_map(
        "q", ["d1"], {"d1": doc("d1", "Tea lowered blood pressure.")}, "snap"
    )
    return g, pm


def test_truncated_output_is_a_typed_outage_and_charges_actual_tokens(replying):
    cut = '{"claims":[{"text":"Tea lowered","citations":[{"passage_id":"d1#p0","quote":"Tea low'
    replying.reply = {
        "choices": [{"message": {"content": cut}, "finish_reason": "length"}],
        "usage": {"prompt_tokens": 120, "completion_tokens": 400},
    }
    g, pm = _provider(replying)
    with pytest.raises(generators.GeneratorUnavailable) as e:
        g.generate("q", pm)
    assert e.value.code == "output_truncated"
    assert g.ceiling.used == 520 and g.ceiling.unknown_usage_calls == 0  # not the reservation


def test_complete_json_that_hit_the_cap_is_still_not_trusted(replying):
    # finish_reason "length" with a syntactically complete object: the model was cut off, so
    # trailing claims may be missing; the answer is not used
    replying.reply = {
        "choices": [{"message": {"content": '{"claims":[]}'}, "finish_reason": "length"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 400},
    }
    g, pm = _provider(replying)
    with pytest.raises(generators.GeneratorUnavailable, match="output_truncated"):
        g.generate("q", pm)


def test_wrong_shape_output_charges_reported_usage_not_the_whole_reservation(replying):
    replying.reply = {
        "choices": [{"message": {"content": '{"nope": 1}'}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 30, "completion_tokens": 5},
    }
    g, pm = _provider(replying)
    with pytest.raises(generators.GeneratorUnavailable, match="malformed_output"):
        g.generate("q", pm)
    assert g.ceiling.used == 35 and g.ceiling.unknown_usage_calls == 0


def test_a_normal_stop_is_unchanged(replying):
    ok = {"claims": [{"text": "Tea lowered blood pressure.", "citations": []}]}
    replying.reply = {
        "choices": [{"message": {"content": json.dumps(ok)}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 30, "completion_tokens": 20},
    }
    g, pm = _provider(replying)
    out = g.generate("q", pm)
    assert out.claims and out.usage["input_tokens"] == 30 and g.ceiling.used == 50


# ======================================================================================
# False abstention found by re-running Qwen on the dev set: a causal paraphrase
# ("make" for "cause") was rejected because the verb picker chose a participle.
# ======================================================================================
SRC_INJ = (
    "Prompt injection attacks cause language models to follow instructions "
    "embedded in retrieved documents."
)


@pytest.mark.parametrize(
    "claim_text",
    [
        "Prompt injection attacks make language models follow embedded instructions.",
        "Prompt injection attacks cause language models to follow embedded instructions.",
        "Prompt injection attacks lead language models to follow embedded instructions.",
    ],
)
def test_causal_verb_paraphrases_are_still_supported(claim_text):
    q = "do prompt injection attacks make language models follow embedded instructions"
    r = run(
        [doc("d1", SRC_INJ)],
        [claim(claim_text, ("d1#p0", "Prompt injection attacks cause language models"))],
        q,
    )
    assert r.status == "answered" and len(r.claims) == 1


@pytest.mark.parametrize(
    "claim_text",
    [
        "Language models cause prompt injection attacks.",  # roles swapped
        "Prompt injection attacks make sleep improve memory.",  # unrelated outcome
    ],
)
def test_causal_paraphrase_tolerance_does_not_admit_reversed_or_unrelated_claims(claim_text):
    q = "do prompt injection attacks affect language models"
    r = run(
        [doc("d1", SRC_INJ)],
        [claim(claim_text, ("d1#p0", "Prompt injection attacks cause language models"))],
        q,
    )
    assert not r.claims
