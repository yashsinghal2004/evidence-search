"""Benchmark harness logic on a real (fixture) server and synthetic numbers; no models needed."""

import asyncio
import json
import os
import socket
import sys
import time

import pytest

pytest.importorskip("httpx")
from evidence_search import servebench  # noqa: E402
from evidence_search.loader import FIXTURE_PACKAGE_DIR  # noqa: E402


@pytest.fixture(scope="module")
def fixture_server(tmp_path_factory):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {k: v for k, v in os.environ.items() if not k.startswith("EVIDENCE_")}
    import subprocess

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "--factory",
            "evidence_search.api:create_app",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    base = f"http://127.0.0.1:{port}"
    servebench.wait_ready(base, timeout=60)
    yield base
    servebench.stop_server(proc)


def fixture_expect():
    expected = json.loads((FIXTURE_PACKAGE_DIR / "expected.json").read_text())["bm25"]
    queries = [
        json.loads(line)
        for line in (FIXTURE_PACKAGE_DIR / "queries.jsonl").read_text().splitlines()
    ]
    return queries, {"fingerprint": "none", "rankings": expected}


def test_drive_counts_only_correct_responses_as_success(fixture_server):
    queries, expect = fixture_expect()
    recs, elapsed = asyncio.run(
        servebench.drive(fixture_server, queries, "A", expect, 2, 0, 1, count=24)
    )
    s = servebench.summarize(recs, elapsed)
    assert s["n_total"] == 24 and s["n_ok"] == 24 and s["non_200"] == 0 and s["id_mismatch"] == 0
    assert elapsed > 0 and s["rps_ok"] == pytest.approx(24 / elapsed) and s["small_sample_warning"]


def test_wrong_model_or_wrong_ids_are_failures_not_successes(fixture_server):
    queries, expect = fixture_expect()
    bad_fp = {**expect, "fingerprint": "someone-elses-weights"}
    recs, el = asyncio.run(servebench.drive(fixture_server, queries, "A", bad_fp, 1, 0, 1, count=6))
    s = servebench.summarize(recs, el)
    assert s["n_ok"] == 0 and s["wrong_variant"] == 6 and s["p95_ms"] is None
    swapped = {"fingerprint": "none", "rankings": {q["id"]: ["zzz"] for q in queries}}
    recs, el = asyncio.run(
        servebench.drive(fixture_server, queries, "A", swapped, 1, 0, 1, count=6)
    )
    s = servebench.summarize(recs, el)
    assert s["n_ok"] == 0 and s["id_mismatch"] == 6


def test_unavailable_variant_responses_are_counted_non_200(fixture_server):
    queries, expect = fixture_expect()
    recs, el = asyncio.run(servebench.drive(fixture_server, queries, "G", expect, 1, 0, 1, count=3))
    s = servebench.summarize(recs, el)
    assert s["non_200"] == 3 and s["n_ok"] == 0


def test_percentiles_and_selection_rule():
    assert servebench.percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 0.95) == 10
    assert servebench.percentile([], 0.5) is None

    def run(p95, n_ok=200, n=200):
        return {"c1_rep0": {"p95_ms": p95, "n_total": n, "n_ok": n_ok}}

    summary = {
        "A": {"runs": run(20)},
        "E": {"runs": run(40)},
        "F": {"runs": run(900)},
        "G": {"runs": run(400, n_ok=150)},  # 25% bad: ineligible despite P95 < 500
    }
    quality = {"A": 0.70, "E": 0.65, "F": 0.80, "G": 0.82}
    d = servebench.decide(summary, quality)
    by = {r["variant"]: r for r in d["rows"]}
    assert not by["F"]["eligible"] and "budget" in by["F"]["excluded_because"][0]
    assert not by["G"]["eligible"] and "failure" in by["G"]["excluded_because"][0]
    assert d["chosen"] == "A"  # best eligible is A (0.70); E is 0.05 below and A is faster anyway
    quality["G"] = 0.70
    summary["G"] = {"runs": run(400)}
    assert servebench.decide(summary, quality)["chosen"] == "A"  # fastest within tolerance
    quality["E"] = 0.75  # E now beats A by more than the 0.01 tolerance
    assert servebench.decide(summary, quality)["chosen"] == "E"


def test_rss_sampler_reports_a_peak_for_a_real_process():
    import psutil

    s = servebench.RssSampler(psutil.Process().pid, period=0.05)
    s.start()
    t0 = time.time()
    blob = bytearray(40 * 2**20)  # noqa: F841 - keep 40 MB resident while sampling
    time.sleep(0.3)
    s.stop()
    assert len(s.samples) >= 3 and s.peak_between(t0, time.time()) >= 40 * 2**20
