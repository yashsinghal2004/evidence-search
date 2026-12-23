import json

import pytest
from fastapi.testclient import TestClient

from evidence_search.api import FIXTURE_DIR, create_app
from evidence_search.bm25 import BM25Index
from evidence_search.cli import main as cli_main
from evidence_search.corpus import load_corpus, load_queries
from evidence_search.service import Searcher
from evidence_search.tokenize import tokenize
from evidence_search.types import Document, InvalidRequest

EXPECTED = json.loads((FIXTURE_DIR / "expected.json").read_text())["bm25"]
QUERIES = {q["id"]: q["text"] for q in load_queries(FIXTURE_DIR / "queries.jsonl")}


@pytest.fixture(scope="module")
def searcher():
    return Searcher(load_corpus(FIXTURE_DIR / "corpus.jsonl"))


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app())


def test_fixture_shape():
    docs = load_corpus(FIXTURE_DIR / "corpus.jsonl")
    assert len(docs) >= 12 and len(QUERIES) == 6
    assert all(isinstance(d.id, str) for d in docs)


@pytest.mark.parametrize("qid", sorted(QUERIES))
def test_expected_rankings(searcher, qid):
    got = [r.doc_id for r in searcher.search(QUERIES[qid], 10).results]
    assert got == EXPECTED[qid]


def test_tokenizer_compounds_and_digits():
    assert tokenize("IL-6 in the T-cell") == ["il-6", "il", "6", "t-cell", "t", "cell"]
    assert tokenize("the of and") == []


def test_tie_broken_by_doc_id_even_when_input_order_reversed():
    docs = [Document("b", "same", "same words here"), Document("a", "same", "same words here")]
    assert [i for i, _ in BM25Index(docs).search("same words", 5)] == ["a", "b"]


def test_no_zero_score_results(searcher):
    # q5 has tokens but none in the corpus vocabulary; must not return arbitrary docs.
    assert searcher.search(QUERIES["q5"], 10).results == []


def test_query_with_partial_overlap_only_returns_overlapping_docs(searcher):
    out = searcher.search("zebrafish unicorn", 10).results
    assert [r.doc_id for r in out] == ["d12", "d13"]


@pytest.mark.parametrize("q,k", [("", 5), ("   ", 5), ("x" * 501, 5), ("sleep", 0), ("sleep", 11)])
def test_validation_rejects(searcher, q, k):
    with pytest.raises(InvalidRequest):
        searcher.search(q, k)


def test_result_fields(searcher):
    r = searcher.search("fiber", 3).results[0]
    assert r.rank == 1 and r.source_ranks == {"bm25": 1} and "bm25" in r.scores and r.snippet


def test_duplicate_ids_rejected(tmp_path):
    p = tmp_path / "c.jsonl"
    p.write_text('{"id":"x","title":"a","text":"b"}\n{"id":"x","title":"a","text":"b"}\n')
    with pytest.raises(ValueError, match="duplicate"):
        load_corpus(p)


# ---- API ----
def test_api_ranking_matches_expected(client):
    r = client.post("/v1/search", json={"query": QUERIES["q3"], "mode": "bm25", "top_k": 10})
    body = r.json()
    assert r.status_code == 200
    assert [d["id"] for d in body["results"]] == EXPECTED["q3"]
    assert body["pipeline"] == "bm25" and body["provisional"] is False  # explicit mode
    assert body["data_version"] == "offline-fixture-tiny" and body["request_id"]


def test_api_auto_defaults_to_provisional_bm25(client):
    body = client.post("/v1/search", json={"query": "fiber"}).json()
    assert body["pipeline"] == "bm25" and body["requested_mode"] == "auto"
    assert body["provisional"] is True


def test_api_empty_result_is_200_not_error(client):
    r = client.post("/v1/search", json={"query": "the and of", "mode": "bm25"})
    assert r.status_code == 200 and r.json()["results"] == []


@pytest.mark.parametrize(
    "payload",
    [
        {"query": ""},
        {"query": "  "},
        {"query": "x" * 501},
        {"query": "a", "top_k": 0},
        {"query": "a", "top_k": 11},
        {"query": "a", "mode": "magic"},
        {},
    ],
)
def test_api_rejects_bad_input(client, payload):
    assert client.post("/v1/search", json=payload).status_code == 422


def test_api_unavailable_mode_fails_clearly(client):
    r = client.post("/v1/search", json={"query": "sleep", "mode": "rerank"})
    assert r.status_code == 503 and r.json()["detail"]["error"] == "mode_unavailable"


def test_api_json_escaping_is_data_only(client):
    # HTML never reaches a template server-side; the response is JSON, escaping is the UI's job.
    r = client.post("/v1/search", json={"query": "<script>alert(1)</script>"})
    assert r.status_code == 200


def test_cli_and_api_return_same_ids(client, capsys):
    q = QUERIES["q3"]
    assert cli_main(["search", q, "--top-k", "10", "--json"]) == 0
    cli_ids = [r["doc_id"] for r in json.loads(capsys.readouterr().out)["results"]]
    api_ids = [
        d["id"]
        for d in client.post("/v1/search", json={"query": q, "mode": "bm25", "top_k": 10}).json()[
            "results"
        ]
    ]
    assert cli_ids == api_ids


def test_cli_rejects_blank(capsys):
    assert cli_main(["search", "  "]) == 2
