"""Offline answer demo on the 14-document fixture: a supported answer, an abstention, and what
happens when the verifier is unavailable. No model, no network. NONE of these used a real
generator: the answers are extractive (verbatim sentences) and the outage is a labelled test double.

    python -m evidence_search.demo
"""

from __future__ import annotations

import asyncio
import json
import sys

from .api import create_app
from .rag.verify import FlakyVerifier

SUPPORTED = "does dietary fiber intake increase gut microbiome diversity"
ABSTAIN = "does lunar gravity change origami folding"
DEMO_QUESTIONS = (SUPPORTED, ABSTAIN)


def call(app, path: str, body: dict) -> tuple[int, dict]:
    """POST JSON to the ASGI app in-process. Needs no HTTP client library, so the demo also
    runs from a runtime-only (wheel) install."""
    payload = json.dumps(body).encode()

    async def go():
        sent, out, chunks = False, {}, []

        async def receive():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": payload, "more_body": False}
            return {"type": "http.disconnect"}

        async def send(m):
            if m["type"] == "http.response.start":
                out["status"] = m["status"]
            elif m["type"] == "http.response.body":
                chunks.append(m.get("body", b""))

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(payload)).encode()),
            ],
            "client": ("127.0.0.1", 1),
            "server": ("demo", 80),
        }
        await app(scope, receive, send)
        return out["status"], json.loads(b"".join(chunks))

    return asyncio.run(go())


def _show(title: str, j: dict) -> None:
    print(f"\n== {title}\nstatus: {j['status']}  mode: {j['mode']}  reason: {j.get('reason')}")
    print(f"request_id: {j.get('request_id')}")
    for c in j["claims"]:
        print(f"  claim: {c['text']}")
        for ct in c["citations"]:
            where = f"[{ct['passage_id']}] {ct['title']}"
            print(f"    source {where}: '{ct['quote']}' (chars {ct['start']}-{ct['end']})")
    if j["status"] in ("insufficient_evidence", "verification_unavailable") and j["sources"]:
        print(f"  passages shown instead: {[s['passage_id'] for s in j['sources']]}")
    r = j.get("retrieval", {})
    print(
        f"  retrieval: {r.get('actual_variant')} index {r.get('index_snapshot')}  timings(ms): "
        + ", ".join(
            f"{k}={'skipped' if v is None else round(v, 2)}" for k, v in j["timings_ms"].items()
        )
    )


def run() -> int:
    ok = True
    app0 = create_app()
    a = call(app0, "/v1/answer", {"question": SUPPORTED})[1]
    _show("1. supported answer (extractive, verbatim sentences)", a)
    ok &= (
        a["status"] == "answered"
        and bool(a["claims"])
        and all(ct["quote"] for cl in a["claims"] for ct in cl["citations"])
    )
    b = call(app0, "/v1/answer", {"question": ABSTAIN})[1]
    _show("2. abstention", b)
    ok &= b["status"] == "insufficient_evidence" and not b["claims"]
    app = create_app(verifier=FlakyVerifier(True))  # TEST DOUBLE verifier that always fails
    d = call(app, "/v1/answer", {"question": SUPPORTED})[1]
    _show("3. verifier unavailable (test double): no unchecked claim is released", d)
    ok &= d["status"] == "verification_unavailable" and not d["claims"]
    s = call(app, "/v1/search", {"query": SUPPORTED})[0]
    print(f"\nsearch while the verifier is down: HTTP {s}")
    ok &= s == 200
    print("\nGenerator used in all three: none (extractive rules; test-double verifier).")
    print("demo:", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(run())
