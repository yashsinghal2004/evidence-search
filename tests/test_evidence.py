"""Drift check between the README's generated block and the saved run files (model-free)."""

import json
import shutil
from pathlib import Path

import pytest

from evidence_search import evidence

NEEDED = [
    ("runs", evidence.FINAL_EVAL, "metrics.json"),
    ("runs", evidence.DECISION, "result.json"),
    ("runs", evidence.SERVING, "summary.json"),
    ("runs", evidence.SCALE, "results.json"),
]
MISSING = [str(Path(*p)) for p in NEEDED if not Path(*p).exists()]
needs_runs = pytest.mark.skipif(bool(MISSING), reason=f"BLOCKED: saved results absent: {MISSING}")


@pytest.fixture
def tmp_repo(tmp_path):
    for p in NEEDED:
        dst = tmp_path.joinpath(*p)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(Path(*p), dst)
    shutil.copy("README.md", tmp_path / "README.md")
    return tmp_path


@needs_runs
def test_repository_readme_matches_saved_results():
    assert evidence.check(Path("README.md"), Path(".")) == 0


@needs_runs
def test_check_fails_when_a_readme_number_is_changed(tmp_repo, capsys):
    readme = tmp_repo / "README.md"
    text = readme.read_text(encoding="utf-8")
    assert "| 2,389 |" in text
    readme.write_text(text.replace("| 2,389 |", "| 2,089 |"), encoding="utf-8")
    assert evidence.check(readme, tmp_repo) == 1
    assert "2,389" in capsys.readouterr().out  # the diff names the true value


@needs_runs
def test_check_fails_when_the_saved_data_changes_units_or_run(tmp_repo):
    path = tmp_repo / "runs" / evidence.SCALE / "results.json"
    res = json.loads(path.read_text(encoding="utf-8"))
    res["hnsw"]["serialized_bytes"] = int(
        res["hnsw"]["serialized_bytes"] / 2**20 * 1e6
    )  # MB, not MiB
    path.write_text(json.dumps(res), encoding="utf-8")
    assert evidence.check(tmp_repo / "README.md", tmp_repo) == 1


@needs_runs
def test_write_repairs_a_drifted_block(tmp_repo):
    readme = tmp_repo / "README.md"
    readme.write_text(
        readme.read_text(encoding="utf-8").replace("| 13 |", "| 31 |"), encoding="utf-8"
    )
    assert evidence.check(readme, tmp_repo) == 1
    assert evidence.write(readme, tmp_repo) == 0
    assert evidence.check(readme, tmp_repo) == 0


def test_block_without_markers_is_an_error(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("no markers here", encoding="utf-8")
    with pytest.raises(SystemExit, match="evidence"):
        evidence.current_block(readme.read_text(encoding="utf-8"))
