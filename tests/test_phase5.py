import pytest

pytest.importorskip("torch")

import numpy as np

from evidence_search.rerank import rerank_ids


def test_candidates_preserved_and_tail_order_kept():
    ids = ["a", "b", "c", "d", "e"]
    out = rerank_ids(ids, np.array([0.1, 0.9, 0.5]), depth=3)
    assert out == ["b", "c", "a", "d", "e"]
    assert sorted(out) == sorted(ids)


def test_ordering_by_raw_score_desc_ties_by_id():
    out = rerank_ids(["z", "y", "x"], np.array([1.0, 1.0, 2.0]), depth=3)
    assert out == ["x", "y", "z"]


def test_depth_larger_than_list_and_zero():
    assert rerank_ids(["a", "b"], np.array([0.0, 1.0]), depth=10) == ["b", "a"]
    assert rerank_ids(["a", "b"], np.array([]), depth=0) == ["a", "b"]
