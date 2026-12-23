import json

import numpy as np
import pytest

from evidence_search import dense
from evidence_search.dense import DenseIndex, IndexSpec, StaleIndexError
from evidence_search.fusion import rrf


def test_rrf_math_and_missing_contributions():
    out = dict(rrf({"a": ["x", "y"], "b": ["y", "z"]}, k=60))
    assert out["x"] == pytest.approx(1 / 61)
    assert out["y"] == pytest.approx(1 / 62 + 1 / 61)
    assert out["z"] == pytest.approx(1 / 62)  # absent from list a contributes 0


def test_rrf_order_and_stable_ties():
    fused = rrf({"a": ["b", "a"], "b": ["a", "b"]})  # symmetric -> exact tie
    assert [d for d, _ in fused] == ["a", "b"]
    assert [d for d, _ in rrf({"a": ["q", "p"]}, top_k=1)] == ["q"]


def _spec(**kw):
    base = dict(corpus_sha256="c", model="m", model_revision="r")
    return IndexSpec(**{**base, **kw})


def _save(tmp_path, vecs, ids, spec):
    (tmp_path / "manifest.json").write_text(
        json.dumps({"spec": spec.__dict__, "dim": vecs.shape[1], "n_docs": len(ids)})
    )
    np.save(tmp_path / "vectors.npy", vecs.astype(np.float32))
    (tmp_path / "doc_ids.json").write_text(json.dumps(ids))


def _unit(n, d, seed=0):
    v = np.random.default_rng(seed).normal(size=(n, d)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_inner_product_equals_cosine_for_unit_vectors():
    v = _unit(50, 16)
    idx = DenseIndex(v, [f"d{i:02d}" for i in range(50)], {})
    q = _unit(1, 16, seed=1)[0]
    got = dict(idx.search_vec(q, 50))
    for i in (0, 7, 33):
        cos = float(v[i] @ q / (np.linalg.norm(v[i]) * np.linalg.norm(q)))
        assert got[f"d{i:02d}"] == pytest.approx(cos, abs=1e-6)


def test_dense_ties_break_by_id():
    v = np.tile(_unit(1, 8), (3, 1))
    idx = DenseIndex(v, ["b", "c", "a"], {})
    assert [d for d, _ in idx.search_vec(v[0], 3)] == ["a", "b", "c"]


def test_reload_roundtrip_and_stale_rejection(tmp_path):
    v, ids, spec = _unit(5, 8), list("abcde"), _spec()
    _save(tmp_path, v, ids, spec)
    loaded = DenseIndex.load(tmp_path, spec)
    assert loaded.ids == ids and loaded.vectors.dtype == np.float32
    assert loaded.vectors.flags["C_CONTIGUOUS"]
    for change in (
        {"corpus_sha256": "other"},
        {"model_revision": "x"},
        {"max_seq_length": 128},
        {"normalized": False},
        {"doc_format": "title only"},
    ):
        with pytest.raises(StaleIndexError):
            DenseIndex.load(tmp_path, _spec(**change))
    with pytest.raises(StaleIndexError):
        DenseIndex.load(tmp_path / "nope", spec)


def test_corpus_fingerprint_changes_with_text():
    from evidence_search.types import Document

    a = [Document("1", "t", "x")]
    assert dense.corpus_fingerprint(a) != dense.corpus_fingerprint([Document("1", "t", "y")])
