"""Offline smoke test: fixture -> API (in process) -> compare with hand-derived rankings.
No network, no model downloads."""

from __future__ import annotations

import json
import sys

from fastapi.testclient import TestClient

from .api import FIXTURE_DIR, create_app
from .corpus import load_queries


def run() -> int:
    expected = json.loads((FIXTURE_DIR / "expected.json").read_text(encoding="utf-8"))["bm25"]
    client = TestClient(create_app())
    failures = 0
    for q in load_queries(FIXTURE_DIR / "queries.jsonl"):
        r = client.post("/v1/search", json={"query": q["text"], "mode": "bm25", "top_k": 10})
        got = [d["id"] for d in r.json()["results"]] if r.status_code == 200 else r.status_code
        ok = got == expected[q["id"]]
        failures += not ok
        print(
            f"{'PASS' if ok else 'FAIL'} {q['id']} ({q['kind']}): got={got} "
            f"expected={expected[q['id']]}"
        )
    from .demo import run as demo_run

    failures += demo_run()
    print("smoke:", "OK" if not failures else f"{failures} FAILED", "[offline fixture]")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(run())
