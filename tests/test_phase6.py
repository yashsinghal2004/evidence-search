import asyncio
import json
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from evidence_search.api import STATIC_DIR, create_app
from evidence_search.dense import StaleIndexError


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("EVIDENCE_FEEDBACK_DIR", str(tmp_path / "fb"))
    return TestClient(create_app())


def test_full_request_path_and_fields(client):
    r = client.post("/v1/search", json={"query": "dietary fiber intake", "mode": "bm25"})
    b = r.json()
    assert r.status_code == 200 and b["pipeline"] == "bm25" and b["results"][0]["id"] == "d09"
    assert b["model_version"] == "bm25-only" and "total" in b["timings_ms"]
    assert b["fallback_reason"] is None


def test_health_and_metrics(client):
    assert client.get("/health/live").json() == {"status": "live"}
    ready = client.get("/health/ready").json()
    assert ready["status"] == "ready" and ready["fixture_demo"] is True
    client.post("/v1/search", json={"query": "fiber", "mode": "bm25"})
    text = client.get("/metrics").text
    assert 'es_requests_total{client="api",mode="bm25",status="200"} 1' in text
    assert "es_request_ms_bucket" in text and "fiber" not in text  # no query text in telemetry


def test_unavailable_explicit_mode_fails_clearly(client):
    r = client.post("/v1/search", json={"query": "sleep", "mode": "dense"})
    assert r.status_code == 503 and r.json()["detail"]["error"] == "mode_unavailable"


def test_auto_degrades_visibly(monkeypatch):
    monkeypatch.setenv("EVIDENCE_AUTO_MODE", "rerank")
    c = TestClient(create_app())
    b = c.post("/v1/search", json={"query": "dietary fiber intake", "mode": "auto"}).json()
    assert b["pipeline"] == "bm25" and "unavailable" in b["fallback_reason"]
    m = c.get("/metrics").text
    assert 'es_fallbacks_total{frm="rerank",to="hybrid"}' in m


def test_unavailable_index_refuses_to_start(monkeypatch, tmp_path):
    pytest.importorskip("sentence_transformers")
    monkeypatch.setenv("EVIDENCE_INDEX", str(tmp_path / "missing"))
    with pytest.raises(StaleIndexError):
        create_app()


def test_timeout_returns_504_and_frees_slot(monkeypatch):
    monkeypatch.setenv("TIMEOUT_S", "0.2")
    monkeypatch.setenv("MAX_CONCURRENCY", "1")
    app = create_app()
    real = app.state.searcher.search

    def slow(*a, **k):
        time.sleep(0.6)
        return real(*a, **k)

    app.state.searcher.search = slow
    c = TestClient(app)
    assert c.post("/v1/search", json={"query": "fiber", "mode": "bm25"}).status_code == 504
    time.sleep(0.8)  # worker thread finishes -> slot released
    app.state.searcher.search = real
    assert c.post("/v1/search", json={"query": "fiber", "mode": "bm25"}).status_code == 200


def test_overload_returns_429(monkeypatch):
    monkeypatch.setenv("MAX_CONCURRENCY", "1")
    monkeypatch.setenv("MAX_QUEUE", "0")
    monkeypatch.setenv("TIMEOUT_S", "3")
    app = create_app()
    real = app.state.searcher.search

    def slow(*a, **k):
        time.sleep(0.5)
        return real(*a, **k)

    app.state.searcher.search = slow

    async def go():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://t"
        ) as ac:
            body = {"query": "fiber", "mode": "bm25"}
            return await asyncio.gather(*[ac.post("/v1/search", json=body) for _ in range(3)])

    codes = sorted(r.status_code for r in asyncio.run(go()))
    assert codes == [200, 429, 429]


def test_feedback_requires_consent_and_stores_minimal_fields(client, tmp_path):
    bad = client.post(
        "/v1/feedback",
        json={"request_id": "r", "doc_id": "d1", "rank": 1, "label": "relevant", "consent": False},
    )
    assert bad.status_code == 400
    ok = client.post(
        "/v1/feedback",
        json={"request_id": "r", "doc_id": "d1", "rank": 1, "label": "relevant", "consent": True},
    )
    assert ok.status_code == 202
    row = json.loads((tmp_path / "fb" / "feedback.jsonl").read_text().splitlines()[0])
    assert set(row) == {"ts", "request_id", "doc_id", "rank", "label", "model_version"}


def test_ui_never_uses_innerhtml_for_data():
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    assert "innerHTML" not in html and "document.write" not in html
    assert Path(STATIC_DIR / "index.html").exists()


def test_home_page_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Evidence Search" in r.text
