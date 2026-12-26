"""End-to-end HTTP checks of a running (or spawned) server, using only the standard library.

  python -m evidence_search.selfcheck --spawn      # start uvicorn from THIS install, check, stop
  python -m evidence_search.selfcheck --url http://127.0.0.1:8000 [--real]

Used by CI against the installed wheel (run from an empty directory) and against the Docker image,
so a green run proves the UI, examples, health, metrics and search endpoints work outside the
source tree. It checks the fixture profile unless --real is given."""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

PROM_LINE = re.compile(r"^[a-zA-Z_:][a-zA-Z0-9_:]*(\{[^}]*\})? [-+0-9.eE]+$|^#")
QUERY = "dietary fiber intake"


def http(method: str, url: str, body: dict | None = None, timeout: float = 30):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        url, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8")


def run_checks(base: str, real: bool = False, expect_report: bool | None = None) -> list[tuple]:
    out: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        out.append((name, bool(ok), detail))

    s, t = http("GET", f"{base}/")
    check("GET / serves the UI", s == 200 and "Evidence Search" in t and "<select" in t, f"{s}")
    s, t = http("GET", f"{base}/v1/examples")
    ex = json.loads(t) if s == 200 else {}
    heads = [e["query"] for e in ex.get("examples", [])]
    check("GET /v1/examples", s == 200 and bool(heads), f"{s} {len(heads)} examples")
    if not real:
        check(
            "fixture examples are fixture-specific",
            QUERY in heads and ex.get("profile") == "fixture",
        )
    else:
        check(
            "real examples cover keywords/learned/failure",
            {e["kind"] for e in ex["examples"]} >= {"keywords_win", "learned_win", "failure"},
        )
    s, t = http("GET", f"{base}/report")
    if expect_report is None:
        check("GET /report answers 200 or a clear 404", s in (200, 404), f"{s}")
    else:
        check("GET /report", (s == 200) == expect_report, f"{s}")
    s, t = http("GET", f"{base}/health/live")
    check("GET /health/live", s == 200 and json.loads(t)["status"] == "live")
    s, t = http("GET", f"{base}/health/ready")
    ready = json.loads(t)
    check("GET /health/ready", s == 200 and ready["status"] == "ready", t[:120])
    check(
        "fixture flag matches the profile",
        ready["fixture_demo"] is (not real),
        str(ready["fixture_demo"]),
    )
    s, t = http("GET", f"{base}/v1/variants")
    meta = json.loads(t)
    check("GET /v1/variants", s == 200 and meta["fixture_demo"] is (not real))
    s, t = http("POST", f"{base}/v1/search", {"query": QUERY, "mode": "bm25", "top_k": 3})
    body = json.loads(t)
    if not real:
        ids = [r["id"] for r in body["results"]]
        check(
            "POST /v1/search known result (fixture)",
            s == 200 and ids == ["d09", "d08", "d03"],
            str(ids),
        )
    else:
        check("POST /v1/search", s == 200 and body["results"])
    check(
        "response names the variant served",
        body.get("actual_variant") == "A",
        str(body.get("actual_variant")),
    )
    if not real:
        s, t = http("POST", f"{base}/v1/search", {"query": QUERY, "mode": "hybrid"})
        check(
            "unavailable model -> clear 503, no silent switch",
            s == 503 and json.loads(t)["detail"]["error"] == "mode_unavailable",
            f"{s}",
        )
    s, t = http("POST", f"{base}/v1/search", {"query": "   ", "mode": "bm25"})
    check("blank query -> 422", s == 422, f"{s}")
    s, t = http("POST", f"{base}/v1/answer", {"question": QUERY})
    ans = json.loads(t) if s == 200 else {}
    cites = [c for cl in ans.get("claims", []) for c in cl.get("citations", [])]
    check(
        "POST /v1/answer returns a cited answer or a labelled abstention",
        s == 200
        and ans.get("status") in ("answered", "insufficient_evidence")
        and (ans["status"] != "answered" or all(c["quote"] and c["link"] for c in cites)),
        f"{s} {ans.get('status')}",
    )
    s, t = http("POST", f"{base}/v1/answer", {"question": "should I take 500 mg for my pain"})
    check(
        "personal medical request is declined",
        s == 200 and json.loads(t)["status"] == "declined_out_of_scope",
        f"{s}",
    )
    s, t = http("GET", f"{base}/metrics")
    bad = [ln for ln in t.splitlines() if ln and not PROM_LINE.match(ln)]
    check("GET /metrics is valid exposition text", s == 200 and not bad, "; ".join(bad[:3]))
    check(
        "query text never appears in metrics",
        "fiber" not in t.lower() and "dietary" not in t.lower(),
    )
    check("request counter present", "es_requests_total" in t)
    return out


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def spawn_and_check(real: bool = False) -> list[tuple]:
    port = _free_port()
    env = {k: v for k, v in os.environ.items() if not k.startswith("EVIDENCE_")}
    with tempfile.TemporaryDirectory() as cwd:  # nothing from the source tree is on the path
        env["EVIDENCE_FEEDBACK_DIR"] = os.path.join(cwd, "feedback")
        proc = subprocess.Popen(
            [
                sys.executable,
                "-I",
                "-m",
                "uvicorn",
                "--factory",
                "evidence_search.api:create_app",
                "--port",
                str(port),
                "--log-level",
                "warning",
            ],
            cwd=cwd,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        base = f"http://127.0.0.1:{port}"
        try:
            for _ in range(120):
                try:
                    if http("GET", f"{base}/health/live", timeout=2)[0] == 200:
                        break
                except OSError:
                    time.sleep(0.25)
            else:
                return [("server started", False, "no response within 30 s")]
            return run_checks(base, real)
        finally:
            proc.terminate()
            proc.wait(timeout=20)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--url")
    p.add_argument("--spawn", action="store_true")
    p.add_argument("--real", action="store_true", help="expect the real SciFact profile")
    p.add_argument("--expect-report", choices=["yes", "no"], default=None)
    a = p.parse_args(argv)
    if a.spawn:
        results = spawn_and_check(a.real)
    elif a.url:
        er = None if a.expect_report is None else a.expect_report == "yes"
        results = run_checks(a.url.rstrip("/"), a.real, er)
    else:
        p.error("give --url or --spawn")
    for name, ok, detail in results:
        print(
            f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail and not ok else "")
        )
    failed = [r for r in results if not r[1]]
    print(f"selfcheck: {len(results) - len(failed)}/{len(results)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
