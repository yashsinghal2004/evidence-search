"""Published prose must agree with the published evidence (PR #6 audit, finding 1).

These checks read the README and docs and fail when they cite a run directory that does not exist,
claim that no real model was run, quote token totals that differ from the cited run's records, or
give a provider command that omits the prompt selector. Older reports stay as they are: a document
that legitimately describes an earlier state carries a "Historical record" banner near its top."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DOCS = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
RUN_REF = re.compile(r"runs[\\/](2026\d{4}-\d{6}-[a-z0-9-]+-[0-9a-f]{12})")
RUN_WILDCARD = re.compile(
    r"runs[\\/]2026\d{4}-\d{6}-[a-z0-9-]*[*?]|runs[\\/]2026\d{4}-[\d.]*\.\.\."
)
FENCE = re.compile(r"```[a-z]*\n(.*?)```", re.S)
HISTORICAL = re.compile(r"^>\s*\*\*Historical record", re.M | re.I)

STALE = [
    r"no real language model was run",
    r"only against a local stub",
    r"no model is installed",
    r"ollama is not installed",
    r"no real generator (was run|ran|has run|tested)",
    r"real-model measurement is blocked",
    r"not run: ollama",
    r"whether a local llm answers better is \*\*not yet measured",
]


def _read(p: Path) -> str:
    return p.read_text(encoding="utf-8")


def _is_historical(text: str) -> bool:
    return bool(HISTORICAL.search("\n".join(text.splitlines()[:12])))


@pytest.mark.parametrize("path", DOCS, ids=lambda p: p.name)
def test_cited_run_directories_exist_and_are_spelled_out(path):
    text = _read(path)
    assert not RUN_WILDCARD.search(text), f"{path.name}: a run path is abbreviated or a wildcard"
    for name in sorted(set(RUN_REF.findall(text))):
        assert (ROOT / "runs" / name).is_dir(), f"{path.name} cites runs/{name}, which is missing"


@pytest.mark.parametrize("path", DOCS, ids=lambda p: p.name)
def test_current_documents_do_not_claim_that_no_real_model_was_run(path):
    text = _read(path)
    if _is_historical(text):
        return
    for pat in STALE:
        m = re.search(pat, text, re.I)
        assert not m, f"{path.name}: stale status text {m.group(0)!r}; update it or mark the file"


def test_historical_banner_points_to_the_current_record():
    for path in DOCS:
        text = _read(path)
        if _is_historical(text):
            assert "local_llm_experiment.md" in "\n".join(text.splitlines()[:12]), path.name


def _measured_tokens(run: Path) -> tuple[int, int, int] | None:
    recs = [json.loads(x) for x in (run / "records.jsonl").read_text("utf-8").splitlines() if x]
    rows = [r for r in recs if r["phase"] == "measured" and r["status"] != "declined_out_of_scope"]
    use = [r.get("usage") or {} for r in rows]
    if not any(isinstance(u.get("input_tokens"), int) for u in use):
        return None
    tot = [sum(u.get(k) or 0 for u in use) for k in ("input_tokens", "output_tokens")]
    cached = sum(u.get("cached_input_tokens") or 0 for u in use)
    return tot[0], tot[1], cached


def test_token_totals_quoted_in_the_experiment_page_match_the_cited_runs():
    page = ROOT / "docs" / "local_llm_experiment.md"
    text = _read(page)
    checked = 0
    for name in sorted(set(RUN_REF.findall(text))):
        run = ROOT / "runs" / name
        if "answer-eval" not in name or not (run / "records.jsonl").exists():
            continue
        tok = _measured_tokens(run)
        if tok is None:
            continue
        for value in tok:
            assert f"{value:,}" in text, f"{name}: measured total {value:,} is not in the page"
        checked += 1
    assert checked >= 1, "no cited provider run was checked"


@pytest.mark.parametrize("path", DOCS, ids=lambda p: p.name)
def test_provider_commands_state_the_prompt_version(path):
    for block in FENCE.findall(_read(path)):
        if "--generator provider" in block and "evalrun" in block:
            assert "EVIDENCE_GENERATOR_PROMPT" in block, (
                f"{path.name}: a provider run command does not set EVIDENCE_GENERATOR_PROMPT"
            )


def test_every_baseline_in_a_command_block_exists():
    for path in DOCS:
        for block in FENCE.findall(_read(path)):
            for name in RUN_REF.findall(block):
                assert (ROOT / "runs" / name).is_dir(), f"{path.name}: command uses missing {name}"
