import pytest

pytest.importorskip("torch")

import random

import torch
import torch.nn.functional as F

from evidence_search.train import allowed_mask, contrastive_loss, make_batches


def ex(qid, pos, neg, known=None, ptxt=None):
    return {
        "query_id": qid,
        "positive_id": pos,
        "negative_id": neg,
        "query_positive_ids": known or [pos],
        "positive_text": ptxt or f"text {pos}",
        "negative_text": f"text {neg}",
        "query": qid,
    }


def test_mask_blocks_known_positive_and_duplicate_text_but_not_own():
    batch = [
        ex("q1", "p1", "n1", known=["p1", "p2"]),
        ex("q2", "p2", "n2"),
        ex("q3", "p3", "n3", ptxt="text p1"),
    ]
    m = allowed_mask(batch, with_neg=True)
    assert m[0, 0] and not m[0, 1]  # p2 is a known positive of q1 -> not a negative
    assert not m[2, 0]  # identical text to q3's own positive
    assert m[:, :3].diagonal().all()  # own positive always allowed


def test_loss_ignores_masked_false_negative():
    q = F.normalize(torch.tensor([[1.0, 0.0], [1.0, 0.0]]), dim=-1)
    docs = F.normalize(torch.tensor([[1.0, 0.0], [1.0, 0.0]]), dim=-1)  # identical docs
    unmasked = contrastive_loss(q, docs, torch.ones(2, 2, dtype=torch.bool))
    allowed = torch.tensor([[True, False], [False, True]])
    masked = contrastive_loss(q, docs, allowed)
    assert unmasked > 0.6 and masked < 1e-6


def test_batches_never_contain_conflicting_examples():
    exs = [ex(f"q{i}", f"p{i}", f"n{i}") for i in range(20)]
    exs += [ex("q0", "p0b", "n20", known=["p0", "p0b"]), ex("q0", "p0", "n21")]
    exs[0]["query_positive_ids"] = ["p0", "p0b"]
    for seed in range(5):
        for b in make_batches(exs, 8, random.Random(seed)):
            assert len({e["query_id"] for e in b}) == len(b)
            ids = [d for e in b for d in (e["positive_id"], e["negative_id"])]
            assert len(ids) == len(set(ids))
