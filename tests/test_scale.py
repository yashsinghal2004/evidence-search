"""Sampling guarantees of the scalability experiment, on synthetic collections."""

import numpy as np
import pytest

from evidence_search import scale


def collection(n_docs=300, n_q=60):
    docs = [(f"d{i:04d}", f"document number {i} about topic {i % 17}") for i in range(n_docs)]
    docs += [
        ("dup1", "Document number 5 about topic 5"),
        ("dup2", "  document   number 5 about topic 5 "),
    ]
    queries = [(f"q{i}", f"query text {i}") for i in range(n_q)]
    # queries that also exist as documents (as in BEIR Quora) must never end up on both sides
    docs += [(f"x{i}", f"query text {i}") for i in range(0, n_q, 2)]
    return docs, queries


def test_sampling_is_deterministic_distinct_and_disjoint():
    docs, queries = collection()
    a = scale.sample_corpus_and_queries(docs, queries, 200, 50)
    b = scale.sample_corpus_and_queries(list(reversed(docs)), list(reversed(queries)), 200, 50)
    assert a == b  # independent of input order
    corpus, qs = a
    keys = [scale.norm_text(t) for _, t in corpus]
    assert len(corpus) == 200 and len(set(keys)) == 200
    assert not {scale.norm_text(t) for _, t in qs} & set(keys)  # no query text inside the corpus
    assert len({i for i, _ in corpus}) == 200 and len(qs) == 50


def test_sampling_fails_loudly_when_too_small():
    docs, queries = collection(50, 10)
    with pytest.raises(ValueError, match="distinct"):
        scale.sample_corpus_and_queries(docs, queries, 500, 5)
    with pytest.raises(ValueError, match="usable queries"):
        scale.sample_corpus_and_queries(docs, queries, 20, 500)


def test_estimate_is_proportional():
    e = scale.estimate(100_000, 500.0)
    assert e["vectors_bytes"] == 100_000 * 384 * 4 and e["encode_seconds_estimate"] == 200


def test_flat_matches_numpy_and_hnsw_converges_to_exact_with_ef():
    faiss = pytest.importorskip("faiss")
    rng = np.random.default_rng(0)
    v = rng.standard_normal((3000, 32)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    q = v[:20] + 0.05 * rng.standard_normal((20, 32)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    flat = faiss.IndexFlatIP(32)
    flat.add(v)
    _, exact = flat.search(q, 10)
    for k in range(20):
        assert set(np.argsort(-(v @ q[k]))[:10]) == set(exact[k])
    h = faiss.IndexHNSWFlat(32, 16, faiss.METRIC_INNER_PRODUCT)
    h.hnsw.efConstruction = 100
    h.add(v)
    h.hnsw.efSearch = 256
    _, ids = h.search(q, 10)
    overlap = np.mean([len(set(ids[k]) & set(exact[k])) / 10 for k in range(20)])
    assert overlap > 0.95
