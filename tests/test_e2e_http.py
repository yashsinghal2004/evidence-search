"""Real HTTP requests against a spawned server (fixture profile), run from an empty directory."""

import json
import os
import socket
import subprocess
import sys
import time

import pytest

from evidence_search import selfcheck

SECRET = "zebrafish-blastema-unique-probe-7731"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    cwd = tmp_path_factory.mktemp("elsewhere")
    port = free_port()
    env = {k: v for k, v in os.environ.items() if not k.startswith("EVIDENCE_")}
    env["EVIDENCE_FEEDBACK_DIR"] = str(cwd / "fb")
    log = open(cwd / "server.log", "w")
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
            "info",
        ],
        cwd=cwd,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    base = f"http://127.0.0.1:{port}"
    for _ in range(120):
        try:
            if selfcheck.http("GET", f"{base}/health/live", timeout=2)[0] == 200:
                break
        except OSError:
            time.sleep(0.25)
    else:
        proc.kill()
        pytest.fail("server did not start")
    yield base, cwd / "server.log"
    proc.terminate()
    proc.wait(timeout=20)
    log.close()


def test_selfcheck_passes_against_a_real_server(server):
    base, _ = server
    results = selfcheck.run_checks(base)
    failed = [r for r in results if not r[1]]
    assert not failed, failed


def test_ui_has_variant_controls_and_fixture_is_labelled(server):
    base, _ = server
    html = selfcheck.http("GET", f"{base}/")[1]
    for needle in ('id="left"', 'id="right"', 'id="single"', "OFFLINE FIXTURE DEMO", "variant"):
        assert needle in html
    meta = json.loads(selfcheck.http("GET", f"{base}/v1/variants")[1])
    assert meta["fixture_demo"] is True and [
        v["name"] for v in meta["variants"] if v["available"]
    ] == ["A"]


def test_query_text_is_never_logged_or_used_as_a_metric_label(server):
    base, log = server
    selfcheck.http("POST", f"{base}/v1/search", {"query": SECRET, "mode": "bm25"})
    selfcheck.http("POST", f"{base}/v1/search", {"query": SECRET, "variant": "A"})
    metrics = selfcheck.http("GET", f"{base}/metrics")[1]
    time.sleep(0.3)
    assert SECRET not in metrics and SECRET not in log.read_text()
    assert 'variant="A"' in metrics and "es_variant_requests_total" in metrics


def test_metrics_parse_with_the_prometheus_client_parser(server):
    parser = pytest.importorskip("prometheus_client.parser")
    base, _ = server
    selfcheck.http("POST", f"{base}/v1/search", {"query": "fiber", "mode": "bm25"})
    families = {
        f.name
        for f in parser.text_string_to_metric_families(selfcheck.http("GET", f"{base}/metrics")[1])
    }
    assert {"es_requests", "es_request_ms", "es_inflight", "es_queue_depth"} <= families


def test_feedback_failure_is_not_reported_as_saved(server):
    base, _ = server
    body = {"request_id": "r", "doc_id": "d09", "rank": 1, "label": "relevant", "consent": True}
    assert selfcheck.http("POST", f"{base}/v1/feedback", {**body, "consent": False})[0] == 400
    assert selfcheck.http("POST", f"{base}/v1/feedback", body)[0] == 202


def test_feedback_returns_503_when_it_cannot_write(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from evidence_search.api import create_app

    blocker = tmp_path / "file"
    blocker.write_text("x")
    monkeypatch.setenv("EVIDENCE_FEEDBACK_DIR", str(blocker / "sub"))  # parent is a file -> OSError
    r = TestClient(create_app()).post(
        "/v1/feedback",
        json={"request_id": "r", "doc_id": "d1", "rank": 1, "label": "relevant", "consent": True},
    )
    assert r.status_code == 503 and r.json()["detail"]["error"] == "feedback_not_stored"


def test_fixture_profile_is_detected_for_a_copied_directory(tmp_path):
    import shutil

    from evidence_search.loader import FIXTURE_PACKAGE_DIR, is_fixture_corpus

    copy = tmp_path / "anywhere" / "tiny"
    shutil.copytree(FIXTURE_PACKAGE_DIR, copy)
    assert is_fixture_corpus(copy / "corpus.jsonl")
    (copy / "PROFILE.json").unlink()
    assert not is_fixture_corpus(copy / "corpus.jsonl")
