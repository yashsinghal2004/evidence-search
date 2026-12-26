"""Query-embedding and retrieval-result caches: bounds, expiry, key isolation, and that a cached
result never bypasses citation checks. Offline and deterministic."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient
from tests.test_answer import DOCS, ask, make_app

from evidence_search.cache import BoundedCache, make_key
from evidence_search.service import Searcher
from evidence_search.types import Document


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_cache_hit_miss_expiry_and_lru_eviction():
    clk = Clock()
    c = BoundedCache(max_size=2, ttl_s=10, clock=clk)
    assert c.get("a") == (False, None)
    c.put("a", 1)
    c.put("b", 2)
    assert c.get("a") == (True, 1)  # touching a makes b the oldest
    c.put("c", 3)
    assert c.get("b") == (False, None) and c.evictions == 1 and len(c) == 2
    clk.t = 11
    assert c.get("a") == (False, None) and c.expired == 1
    s = c.stats()
    assert s["eligible_lookups"] == s["hits"] + s["misses"] and s["max_size"] == 2


def test_disabled_cache_never_hits_or_counts():
    c = BoundedCache()
    c.put("a", 1)
    c.enabled = False
    assert c.get("a") == (False, None) and c.hits == 0 and c.misses == 0
    c.put("b", 2)
    assert len(c) == 1


def test_values_are_copied_so_callers_cannot_poison_the_cache():
    c = BoundedCache()
    c.put("k", {"ids": [1, 2]})
    _, v = c.get("k")
    v["ids"].append(99)
    assert c.get("k")[1] == {"ids": [1, 2]}


def test_keys_contain_no_raw_query_text_and_depend_on_every_scope_part():
    k = make_key("res", "scopeA", "bm25", 5, "secret user question")
    assert "secret" not in k and len(k) == 64
    base = ("res", "scopeA", "bm25", 5, "q")
    variants = [
        ("res", "scopeB", "bm25", 5, "q"),
        ("res", "scopeA", "hybrid", 5, "q"),
        ("res", "scopeA", "bm25", 6, "q"),
        ("res", "scopeA", "bm25", 5, "q2"),
    ]
    assert len({make_key(*base), *(make_key(*v) for v in variants)}) == 5


class _Enc:
    def __init__(self):
        self.calls = 0

    def encode(self, texts):
        self.calls += len(texts)
        return np.ones((len(texts), 4), dtype="float32")


class _Dense:
    def search_vec(self, qv, k):
        return [("d1", 0.9), ("d2", 0.8)][:k]


def _dense_searcher():
    docs = [Document("d1", "A", "alpha beta."), Document("d2", "B", "beta gamma.")]
    enc = _Enc()
    return Searcher(docs, dense=_Dense(), encoder=enc), enc


def test_embedding_cache_skips_the_encoder_on_repeat_and_keeps_results_identical():
    s, enc = _dense_searcher()
    s.enable_caches("scope1", result_size=1)
    s.result_cache.enabled = False  # isolate the embedding layer
    a = s.search("alpha", 2, "dense")
    b = s.search("alpha", 2, "dense")
    assert enc.calls == 1 and [r.doc_id for r in a.results] == [r.doc_id for r in b.results]
    assert s.embed_cache.hits == 1 and "cache_lookup" in b.timings_ms
    s.search("different", 2, "dense")
    assert enc.calls == 2


def test_result_cache_hit_returns_same_ranking_and_marks_lookup_only():
    s = Searcher(DOCS)
    s.enable_caches("scope1")
    cold = s.search("coffee alertness", 3, "bm25")
    warm = s.search("coffee alertness", 3, "bm25")
    assert [r.doc_id for r in cold.results] == [r.doc_id for r in warm.results]
    assert set(warm.timings_ms) == {"cache_lookup"} and s.result_cache.hits == 1


def test_cache_is_off_by_default_and_ordinary_search_is_unchanged():
    s = Searcher(DOCS)
    assert s.embed_cache is None and s.result_cache is None
    assert "cache_lookup" not in s.search("coffee", 3, "bm25").timings_ms


def test_scope_isolation_version_change_and_rollback():
    s = Searcher(DOCS)
    s.enable_caches("variantA|data-v1")
    s.search("coffee", 3, "bm25")
    key_v1 = make_key("res", "variantA|data-v1", "bm25", 3, "coffee")
    key_v2 = make_key("res", "variantA|data-v2", "bm25", 3, "coffee")
    assert s.result_cache.get(key_v1)[0] is True and s.result_cache.get(key_v2)[0] is False
    s.result_cache.clear()  # rollback / activation of another generation drops entries
    assert s.result_cache.get(key_v1)[0] is False


def test_api_cached_retrieval_still_passes_citation_checks_after_a_deletion(monkeypatch):
    app = make_app(monkeypatch, {"EVIDENCE_CACHE": 1})
    c = TestClient(app)
    q = "does vitamin D supplementation change fracture rates"
    first = ask(c, q).json()
    assert first["status"] == "answered" and first["timings_ms"]["cache_lookup"] is not None
    second = ask(c, q).json()
    assert second["claims"] == first["claims"]  # identical answer from a cache hit
    stats = c.get("/v1/cache/stats").json()
    assert stats["enabled"] and stats["searchers"][0]["result"]["hits"] >= 1
    # the document is deleted from the live corpus: a cached ranking must not resurrect it
    del app.state.searcher.docs["v1"]
    third = ask(c, q).json()
    assert all(cl["citations"][0]["doc_id"] != "v1" for cl in third["claims"])
    assert third["status"] in ("insufficient_evidence", "answered")


def test_api_cache_disabled_by_default():
    c = TestClient(make_app())
    assert c.get("/v1/cache/stats").json()["enabled"] is False
    assert ask(c, "vitamin D fractures").json()["timings_ms"]["cache_lookup"] is None


def test_bad_cache_limits_rejected():
    with pytest.raises(ValueError):
        BoundedCache(0)
    with pytest.raises(ValueError):
        BoundedCache(1, ttl_s=0)
