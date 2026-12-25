"""Reproducibility plumbing that needs the ML extras; synthetic inputs only."""

import json
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("ir_measures")
pytest.importorskip("matplotlib")

from evidence_search import final_eval, report  # noqa: E402


def make_run(tmp, name, cfg):
    d = tmp / name
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps(cfg))
    return d


def test_final_eval_is_guarded_and_never_touches_test_labels(tmp_path, monkeypatch):
    def forbidden(*a, **k):
        raise AssertionError("test labels must not be read")

    monkeypatch.setattr(final_eval, "load_test_qrels", forbidden)
    monkeypatch.setattr(final_eval, "MANIFEST", tmp_path / "m.json")
    monkeypatch.setattr(final_eval, "LOCK", tmp_path / "lock")
    monkeypatch.delenv("EVIDENCE_ALLOW_TEST", raising=False)
    assert final_eval.main([]) == 2  # no env opt-in
    monkeypatch.setenv("EVIDENCE_ALLOW_TEST", "1")
    assert final_eval.main([]) == 2  # no frozen manifest
    (tmp_path / "m.json").write_text("{}")
    (tmp_path / "lock").write_text("run-x (test set inspected)")
    assert final_eval.main([]) == 2  # already evaluated


def test_training_refuses_existing_checkpoints(tmp_path):
    from evidence_search.train import artifact_clashes

    m, i = tmp_path / "m", tmp_path / "i"
    (m / "D1-seed42" / "epoch2").mkdir(parents=True)
    assert artifact_clashes("D1-seed42", 3, m, i) == [str(m / "D1-seed42" / "epoch2")]
    assert artifact_clashes("D1-seed42-new", 3, m, i) == []


def test_report_rejects_inconsistent_sources(tmp_path):
    ok_e = make_run(
        tmp_path,
        "r1",
        {
            "split": "validation",
            "first_stage": "hybrid",
            "index": "artifacts/index/D1-seed42-e1",
            "cross_encoder_revision": "x",
        },
    )
    bad_b = make_run(
        tmp_path,
        "r2",
        {
            "split": "test",
            "first_stage": "hybrid",
            "index": "artifacts/index/D1-seed42-e1",
            "cross_encoder_revision": "y",
        },
    )
    d1 = make_run(tmp_path, "d1", {})
    (d1 / "epoch_metrics.json").write_text(
        json.dumps(
            [{"epoch": 1, "dense": {"nDCG@10": 0.1}}, {"epoch": 2, "dense": {"nDCG@10": 0.2}}]
        )
    )
    probs = report.validate_sources({"rerank_E": ok_e, "rerank_bm25": bad_b, "train_D1": d1})
    text = " | ".join(probs)
    assert "split is 'test'" in text and "first stage is not bm25" in text
    assert "different cross-encoder revisions" in text
    assert "selected D1 index D1-seed42-e2" in text  # epoch 2 won, but runs used epoch 1


def test_training_completion_is_read_from_artifacts(tmp_path):
    d = make_run(tmp_path, "d1", {"epochs": 3})
    (d / "epoch_metrics.json").write_text(json.dumps([{"epoch": 1}, {"epoch": 2}]))
    (d / "train_curve.json").write_text(json.dumps([{"step": 98, "loss": 0.1}]))
    line = report.train_status_line("D1", d)
    assert "incomplete" in line and "2 of 3 epochs" in line and "step 98" in line
    (d / "status.json").write_text(json.dumps({"state": "interrupted"}))
    assert "interrupted" in report.train_status_line("D1", d)
    (d / "status.json").write_text(json.dumps({"state": "completed"}))
    assert "completed; 2 of 3" in report.train_status_line("D1", d)
    real = report.train_status_line("D1", Path("runs/20261221-232033-train-D1-8b6e9845b23a"))
    assert "incomplete" in real or not Path("runs/20261221-232033-train-D1-8b6e9845b23a").exists()
