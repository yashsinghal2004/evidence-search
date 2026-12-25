"""Reproducibility plumbing, tested on synthetic inputs (no models, no test labels)."""

import json
import stat
from pathlib import Path

import pytest
import tasks

from evidence_search import firststage, freeze, models_cmd, resolve, runs
from evidence_search.dense import IndexSpec, StaleIndexError
from evidence_search.firststage import CandidateError, validate_first_stage

IDS = ["1", "2"]
CORPUS = {f"d{i}" for i in range(120)}


def write_first_stage(tmp_path, *, split="validation", kind="hybrid", index="runs/x", depth=100):
    d = tmp_path / "run"
    d.mkdir()
    (d / "config.json").write_text(
        json.dumps({"split": split, "first_stage": kind, "index": index})
    )
    ranks = {q: [f"d{i}" for i in range(depth)] for q in IDS}
    (d / "first_stage.json").write_text(json.dumps(ranks))
    return d / "first_stage.json"


def check(path, **kw):
    kw = {"retriever": "hybrid", "expect_query_ids": IDS, "corpus_ids": CORPUS, **kw}
    return validate_first_stage(path, **kw)


def test_good_candidates_pass(tmp_path):
    assert check(write_first_stage(tmp_path), expect_index="runs/x")["split"] == "validation"


@pytest.mark.parametrize(
    "kwargs, wanted",
    [
        ({"split": "test"}, "split is 'test'"),
        ({"kind": "bm25"}, "first stage is 'bm25'"),
        ({"index": "artifacts/index/other"}, "need 'runs/x'"),
        ({"depth": 50}, "<100"),
    ],
)
def test_bad_candidates_fail_before_training(tmp_path, kwargs, wanted):
    with pytest.raises(CandidateError, match=wanted):
        check(write_first_stage(tmp_path, **kwargs), expect_index="runs/x")


def test_candidates_with_wrong_queries_or_unknown_docs_fail(tmp_path):
    p = write_first_stage(tmp_path)
    with pytest.raises(CandidateError, match="query ids differ"):
        check(p, expect_query_ids=["1", "3"])
    with pytest.raises(CandidateError, match="not in the corpus"):
        check(p, corpus_ids={"d0"})
    with pytest.raises(CandidateError, match="not found"):
        check(tmp_path / "nope.json")


def test_candidates_without_config_are_rejected(tmp_path):
    p = write_first_stage(tmp_path)
    (p.parent / "config.json").unlink()
    with pytest.raises(CandidateError, match="no config.json"):
        check(p)


def test_runner_forwards_arguments_and_rejects_stray_ones():
    cmd = tasks.plan(
        "train-reranker", ["--first-stage", "runs/x", "--run-id", "a-train-reranker-G-b"]
    )
    assert cmd[0][-4:] == ["--first-stage", "runs/x", "--run-id", "a-train-reranker-G-b"]
    assert [c[-1] for c in tasks.plan("first-stage", [])] == ["hybrid", "bm25"]
    assert len(tasks.plan("first-stage", ["--first-stage", "bm25"])) == 1
    with pytest.raises(SystemExit):
        tasks.plan("lint", ["--whatever"])
    assert tasks.plan("train", ["--tag", "t"])[1][-2:] == ["--tag", "t"]  # D0 and D1 both get it


def test_runner_has_no_hardcoded_windows_paths():
    src = Path("tasks.py").read_text() + "".join(
        p.read_text(encoding="utf-8") for p in Path("src/evidence_search").glob("*.py")
    )
    assert "artifacts\\\\" not in src and 'r"artifacts' not in src


def manifest(d1_epoch=2, d0_epoch=3):
    return {"retriever_selected": {"D0": d0_epoch, "D1": d1_epoch}}


def test_winning_checkpoint_can_be_a_later_epoch():
    metrics = [{"epoch": 1, "dense": {"nDCG@10": 0.5}}, {"epoch": 2, "dense": {"nDCG@10": 0.6}}]
    assert resolve.best_epoch(metrics) == 2
    model, index = resolve.retriever_paths("D1", manifest(2))
    assert model.as_posix().endswith("D1-seed42/epoch2") and index.name == "D1-seed42-e2"
    plan = resolve.variant_plan(manifest(2, 3))
    assert {"D1_dense_e2", "E_hybrid_D1e2", "D0_dense_e3"} <= set(plan)
    assert plan["E_hybrid_D1e2"]["encoder"][0].replace("\\", "/").endswith("D1-seed42/epoch2")
    assert "E_hybrid_D1e2" in freeze.final_variants(3, 2)


def test_historical_windows_paths_are_readable_everywhere():
    assert resolve.portable(r"runs\x\y.json") == Path("runs") / "x" / "y.json"
    assert (
        resolve.posix(r"artifacts\models\D1-seed42\epoch1") == "artifacts/models/D1-seed42/epoch1"
    )


def test_index_spec_comparison_ignores_path_separator_style(tmp_path):
    from evidence_search.dense import DenseIndex

    spec = dict(corpus_sha256="c", model="artifacts/models/D1-seed42/epoch1", model_revision="r")
    idir = tmp_path / "i"
    idir.mkdir()
    (idir / "manifest.json").write_text(
        json.dumps(
            {
                "spec": {
                    **IndexSpec(**{**spec, "model": r"artifacts\models\D1-seed42\epoch1"}).__dict__
                },
                "dim": 2,
            }
        )
    )
    with pytest.raises(FileNotFoundError):  # spec matched; only the (absent) vectors are missing
        DenseIndex.load(idir, IndexSpec(**spec))
    with pytest.raises(StaleIndexError):
        DenseIndex.load(idir, IndexSpec(**{**spec, "model_revision": "other"}))


def test_freeze_refuses_to_overwrite_a_manifest(tmp_path):
    out = tmp_path / "selection_manifest.json"
    out.write_text("{}")
    out.chmod(stat.S_IREAD)
    assert freeze.main(["--out", str(out)]) == 2
    assert out.read_text() == "{}"


def test_new_runs_never_reuse_a_directory_and_run_id_is_checked(tmp_path):
    d = runs.new_run_dir("train-X", {"a": 1}, root=tmp_path, run_id="2030-train-X-custom")
    assert d.name == "2030-train-X-custom" and (d / "config.json").exists()
    with pytest.raises(FileExistsError):
        runs.new_run_dir("train-X", {"a": 1}, root=tmp_path, run_id="2030-train-X-custom")
    with pytest.raises(ValueError, match="must contain"):
        runs.new_run_dir("train-X", {}, root=tmp_path, run_id="whatever")


def test_model_lock_detects_tampering(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    (d / "REVISION").write_text("abc")
    (d / "w.bin").write_bytes(b"weights")
    entry = {"name": "m", "revision": "abc", "files": {"w.bin": models_cmd.sha256(d / "w.bin")}}
    assert models_cmd.verify_model(entry, tmp_path) == []
    (d / "w.bin").write_bytes(b"tampered")
    assert "sha256 mismatch" in models_cmd.verify_model(entry, tmp_path)[0]
    assert "not downloaded" in models_cmd.verify_model({**entry, "name": "gone"}, tmp_path)[0]


def test_repo_lock_lists_both_public_models():
    lock = models_cmd.load_lock()
    assert {m["repo"] for m in lock} == {
        "sentence-transformers/all-MiniLM-L6-v2",
        "cross-encoder/ms-marco-MiniLM-L6-v2",
    }
    assert all(len(m["revision"]) == 40 and m["files"] for m in lock)


def test_resolve_default_first_stage_names_the_fix_command(tmp_path, monkeypatch):
    monkeypatch.setattr(resolve, "MANIFEST", tmp_path / "none.json")
    with pytest.raises(CandidateError, match="tasks.py first-stage"):
        firststage.resolve_first_stage(None, "hybrid", root=tmp_path)


def test_index_build_never_replaces_an_existing_index(tmp_path):
    from evidence_search.dense import build_index

    (tmp_path / "minilm-base").mkdir()
    with pytest.raises(FileExistsError, match="--overwrite"):
        build_index([], None, tmp_path / "minilm-base")
