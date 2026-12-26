"""Request-handling reliability: permit ownership, counters, fallback, cancellation, saturation.

Workers are fakes controlled with threading events (no timing guesses): a call blocks until the
test opens its gate, so every interleaving is forced rather than hoped for."""

import asyncio
import threading
import time

import httpx
import pytest

from evidence_search.api import create_app
from evidence_search.service import SearchOutput
from evidence_search.types import SearchResult, validate_query, validate_top_k
from evidence_search.variants import Variant, VariantRegistry


class FakeSearcher:
    def __init__(self, modes=("bm25", "hybrid", "rerank")):
        self._modes = set(modes)
        self.reranker_enabled = True
        self.lock = threading.Lock()
        self.running = self.max_running = self.calls = 0
        self.gate = threading.Event()  # closed: workers block; open: workers run through
        self.gate.set()
        self.fail_modes: set[str] = set()
        self.ran_modes: list[str] = []

    @property
    def available_modes(self):
        return self._modes - (set() if self.reranker_enabled else {"rerank"})

    def search(self, query, top_k=10, mode="bm25"):
        validate_query(query)
        validate_top_k(top_k)
        with self.lock:
            self.running += 1
            self.calls += 1
            self.max_running = max(self.max_running, self.running)
            self.ran_modes.append(mode)
        try:
            assert self.gate.wait(10), "test forgot to open the gate"
            if mode in self.fail_modes:
                raise RuntimeError(f"{mode} exploded")
            res = [SearchResult("d1", "t", "s", 1, {"x": 1.0}, {mode: 1})]
            return SearchOutput(pipeline=mode, results=res, timings_ms={mode: 1.0})
        finally:
            with self.lock:
                self.running -= 1

    async def wait_running(self, n, timeout=5):
        end = time.monotonic() + timeout
        while self.running < n:
            assert time.monotonic() < end, f"only {self.running} workers started, wanted {n}"
            await asyncio.sleep(0.002)


def make_app(monkeypatch, fake=None, conc=2, queue=4, timeout=5, admin=False):
    monkeypatch.setenv("MAX_CONCURRENCY", str(conc))
    monkeypatch.setenv("MAX_QUEUE", str(queue))
    monkeypatch.setenv("TIMEOUT_S", str(timeout))
    monkeypatch.setenv("EVIDENCE_AUTO_MODE", "rerank")
    if admin:
        monkeypatch.setenv("EVIDENCE_ENABLE_ADMIN", "1")
    fake = fake or FakeSearcher()
    reg = VariantRegistry(
        {
            "A": Variant("A", "bm25", fake, "A", fallback=()),
            "E": Variant("E", "hybrid", fake, "E", fallback=("A",)),
            "G": Variant("G", "rerank", fake, "G", fallback=("E", "A")),
        },
        {"bm25": "A", "hybrid": "E", "rerank": "G"},
        profile="real",
        data_version="t",
        model_version="t",
    )
    return create_app(registry=reg), fake


def client(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


def body(mode="auto", **kw):
    return {"query": "fiber", "mode": mode, **kw}


def assert_drained(app):
    adm = app.state.admission
    assert (adm.inflight, adm.waiting, adm.held) == (0, 0, 0)


async def settle(app, timeout=5):
    """Wait until all workers finished (their threads own the permits)."""
    adm, end = app.state.admission, time.monotonic() + timeout
    while adm.inflight or adm.held or adm.waiting:
        assert time.monotonic() < end, (adm.inflight, adm.held, adm.waiting)
        await asyncio.sleep(0.002)


def run(coro):
    return asyncio.run(coro)


def test_success_leaves_counters_at_zero(monkeypatch):
    app, _ = make_app(monkeypatch)

    async def go():
        async with client(app) as c:
            r = await c.post("/v1/search", json=body("bm25"))
            assert r.status_code == 200 and r.json()["actual_variant"] == "A"
            await settle(app)

    run(go())
    assert_drained(app)


def test_invalid_input_is_422_and_releases(monkeypatch):
    app, fake = make_app(monkeypatch)

    async def go():
        async with client(app) as c:
            blank = await c.post("/v1/search", json={"query": "   ", "mode": "bm25"})
            assert blank.status_code == 422 and blank.json()["detail"]["error"] == "invalid_request"
            bad_k = await c.post("/v1/search", json={"query": "x", "mode": "bm25", "top_k": 99})
            assert bad_k.status_code == 422
            await settle(app)
            ok = await c.post("/v1/search", json=body("bm25"))
            assert ok.status_code == 200

    run(go())
    assert_drained(app)


def test_unavailable_explicit_mode_never_reaches_a_worker(monkeypatch):
    fake = FakeSearcher(modes=("bm25",))
    app, _ = make_app(monkeypatch, fake)

    async def go():
        async with client(app) as c:
            for b in (body("hybrid"), body("rerank"), {"query": "q", "variant": "G"}):
                r = await c.post("/v1/search", json=b)
                assert r.status_code == 503 and r.json()["detail"]["error"] == "mode_unavailable"
            u = await c.post("/v1/search", json={"query": "q", "variant": "Z9"})
            assert u.status_code == 422 and u.json()["detail"]["error"] == "unknown_variant"
            both = await c.post("/v1/search", json={"query": "q", "variant": "A", "mode": "bm25"})
            assert both.status_code == 422

    run(go())
    assert fake.calls == 0  # nothing was submitted and nothing silently substituted
    assert_drained(app)


def test_repeated_worker_exceptions_never_corrupt_counters(monkeypatch):
    fake = FakeSearcher()
    fake.fail_modes = {"rerank", "hybrid", "bm25"}
    app, _ = make_app(monkeypatch, fake, conc=2)

    async def go():
        async with client(app) as c:
            for _ in range(12):  # explicit: worker raises -> 503, permit freed exactly once
                r = await c.post("/v1/search", json=body("rerank"))
                assert (
                    r.status_code == 503 and "failed: RuntimeError" in r.json()["detail"]["reason"]
                )
                await settle(app)
                assert app.state.admission.held == 0
            for _ in range(5):  # auto: whole chain fails -> 503 after three attempts each
                r = await c.post("/v1/search", json=body("auto"))
                assert r.status_code == 503
            await settle(app)
            fake.fail_modes.clear()
            # full capacity is still available: two workers can run at the same time
            fake.gate.clear()
            t1 = asyncio.create_task(c.post("/v1/search", json=body("bm25")))
            t2 = asyncio.create_task(c.post("/v1/search", json=body("bm25")))
            await fake.wait_running(2)
            fake.gate.set()
            assert [r.status_code for r in await asyncio.gather(t1, t2)] == [200, 200]
            await settle(app)
            m = (await c.get("/metrics")).text
            assert "es_inflight 0\n" in m and "es_queue_depth 0\n" in m

    run(go())
    assert_drained(app)


def test_auto_falls_back_visibly_and_explicit_does_not(monkeypatch):
    fake = FakeSearcher()
    fake.fail_modes = {"rerank"}
    app, _ = make_app(monkeypatch, fake)

    async def go():
        async with client(app) as c:
            for _ in range(10):
                r = await c.post("/v1/search", json=body("auto"))
                b = r.json()
                assert r.status_code == 200 and b["actual_variant"] == "E"
                assert (
                    b["requested_variant"] == "auto"
                    and "G failed: RuntimeError" in b["fallback_reason"]
                )
            ex = await c.post("/v1/search", json={"query": "q", "variant": "G"})
            assert ex.status_code == 503
            await settle(app)
            assert 'es_fallbacks_total{frm="G",to="E"} 10' in (await c.get("/metrics")).text

    run(go())
    assert "rerank" in fake.ran_modes and fake.ran_modes.count("bm25") == 0
    assert_drained(app)


def test_fallback_attempt_waits_for_admission_and_never_exceeds_limit(monkeypatch):
    fake = FakeSearcher()
    app, _ = make_app(monkeypatch, fake, conc=1, queue=1)
    fake.fail_modes = {"rerank"}

    async def go():
        async with client(app) as c:
            fake.gate.clear()
            r1 = asyncio.create_task(c.post("/v1/search", json=body("auto")))  # G, will fail
            await fake.wait_running(1)
            r2 = asyncio.create_task(c.post("/v1/search", json=body("bm25")))  # queued behind
            while app.state.admission.waiting < 1:
                await asyncio.sleep(0.002)
            fake.gate.set()  # G fails, permit goes to r2, r1's fallback must queue like anyone else
            a, b = await asyncio.gather(r1, r2)
            assert (a.status_code, b.status_code) == (200, 200)
            assert a.json()["actual_variant"] == "E" and a.json()["fallback_reason"]
            await settle(app)

    run(go())
    adm = app.state.admission
    assert fake.max_running == 1 and adm.peak_inflight == 1 and adm.peak_waiting <= 1
    assert_drained(app)


def test_cancel_while_queued_frees_queue_slot(monkeypatch):
    app, fake = make_app(monkeypatch, conc=1, queue=2)

    async def go():
        async with client(app) as c:
            fake.gate.clear()
            first = asyncio.create_task(c.post("/v1/search", json=body("bm25")))
            await fake.wait_running(1)
            queued = [
                asyncio.create_task(c.post("/v1/search", json=body("bm25"))) for _ in range(2)
            ]
            while app.state.admission.waiting < 2:
                await asyncio.sleep(0.002)
            queued[0].cancel()
            with pytest.raises(asyncio.CancelledError):
                await queued[0]
            assert app.state.admission.waiting == 1  # the cancelled request left the queue
            fake.gate.set()
            assert (await first).status_code == 200 and (await queued[1]).status_code == 200
            await settle(app)

    run(go())
    assert fake.calls == 2  # the cancelled request never ran
    assert_drained(app)


def test_cancel_while_running_worker_keeps_its_slot_until_done(monkeypatch):
    app, fake = make_app(monkeypatch, conc=1, queue=2)

    async def go():
        async with client(app) as c:
            fake.gate.clear()
            t1 = asyncio.create_task(c.post("/v1/search", json=body("bm25")))
            await fake.wait_running(1)
            t1.cancel()
            with pytest.raises(asyncio.CancelledError):
                await t1
            adm = app.state.admission
            assert adm.inflight == 1 and adm.held == 1  # abandoned but still running: slot held
            t2 = asyncio.create_task(c.post("/v1/search", json=body("bm25")))
            while adm.waiting < 1:
                await asyncio.sleep(0.002)
            assert fake.running == 1  # the second request cannot start yet
            fake.gate.set()
            assert (await t2).status_code == 200
            await settle(app)

    run(go())
    assert fake.max_running == 1
    assert_drained(app)


def test_saturation_bounds_workers_and_queue(monkeypatch):
    app, fake = make_app(monkeypatch, conc=2, queue=3)

    async def go():
        async with client(app) as c:
            fake.gate.clear()
            tasks = [asyncio.create_task(c.post("/v1/search", json=body("bm25"))) for _ in range(8)]
            adm = app.state.admission
            await fake.wait_running(2)
            while adm.waiting < 3 or not sum(t.done() for t in tasks) == 3:
                await asyncio.sleep(0.002)
            rejected = [t for t in tasks if t.done()]
            assert all(t.result().status_code == 429 for t in rejected)
            assert fake.running == 2 and adm.waiting == 3
            fake.gate.set()
            codes = sorted(r.status_code for r in await asyncio.gather(*tasks))
            assert codes == [200] * 5 + [429] * 3
            await settle(app)
            ok = await c.post("/v1/search", json=body("bm25"))  # recovery
            assert ok.status_code == 200

    run(go())
    adm = app.state.admission
    assert fake.max_running <= 2 and adm.peak_inflight <= 2 and adm.peak_waiting <= 3
    assert_drained(app)


def test_slow_worker_after_timeout_holds_slot_then_recovers(monkeypatch):
    app, fake = make_app(monkeypatch, conc=1, queue=2, timeout=0.3)

    async def go():
        async with client(app) as c:
            fake.gate.clear()
            r1 = await c.post("/v1/search", json=body("bm25"))
            assert r1.status_code == 504 and r1.json()["detail"]["stage"] == "execution"
            adm = app.state.admission
            assert adm.inflight == 1 and adm.held == 1  # thread still running after the 504
            r2 = await c.post("/v1/search", json=body("bm25"))  # waits for the busy slot, times out
            assert r2.status_code == 504 and r2.json()["detail"]["stage"] == "queue"
            assert adm.waiting == 0 and fake.calls == 1
            fake.gate.set()
            await settle(app)
            r3 = await c.post("/v1/search", json=body("bm25"))
            assert r3.status_code == 200

    run(go())
    assert_drained(app)


def test_deadline_covers_wait_plus_every_fallback_attempt(monkeypatch):
    fake = FakeSearcher()
    fake.fail_modes = {"rerank"}
    app, _ = make_app(monkeypatch, fake, conc=2, queue=2, timeout=0.4)
    real = fake.search

    def slow_hybrid(query, top_k=10, mode="bm25"):
        if mode == "hybrid":
            time.sleep(1.0)
        return real(query, top_k, mode)

    fake.search = slow_hybrid

    async def go():
        async with client(app) as c:
            t0 = time.monotonic()
            r = await c.post("/v1/search", json=body("auto"))
            elapsed = time.monotonic() - t0
            assert r.status_code == 504 and elapsed < 0.9  # original deadline, not 0.4 per attempt
            await settle(app, timeout=5)

    run(go())
    assert_drained(app)


def test_isolated_failure_drill_unavailable_mode_and_real_worker_exception(monkeypatch):
    app, fake = make_app(monkeypatch, admin=True)

    async def go():
        async with client(app) as c:
            await c.post("/admin/fault", json={"reranker": "down"})  # mode unavailable
            r = await c.post("/v1/search", json=body("auto"))
            assert (
                r.json()["actual_variant"] == "E" and "G unavailable" in r.json()["fallback_reason"]
            )
            await c.post("/admin/fault", json={"reranker": "up", "worker_error": ["G", "E"]})
            r = await c.post("/v1/search", json=body("auto"))  # genuine exception inside the worker
            assert r.status_code == 200 and r.json()["actual_variant"] == "A"
            assert "G failed: RuntimeError" in r.json()["fallback_reason"]
            assert (await c.post("/v1/search", json=body("rerank"))).status_code == 503
            await c.post("/admin/fault", json={"worker_error": []})
            assert (await c.post("/v1/search", json=body("rerank"))).json()["actual_variant"] == "G"
            await settle(app)

    run(go())
    assert_drained(app)


def test_admin_fault_endpoint_is_absent_by_default(monkeypatch):
    app, _ = make_app(monkeypatch)

    async def go():
        async with client(app) as c:
            return (await c.post("/admin/fault", json={"worker_error": ["A"]})).status_code

    assert run(go()) == 404


def test_ready_when_only_a_non_bm25_variant_is_loaded(monkeypatch):
    app, _ = make_app(monkeypatch)
    only_e = app.state.registry.variants
    for k in ("A", "G"):
        del only_e[k]

    async def go():
        async with client(app) as c:
            return (await c.get("/health/ready")).status_code

    assert run(go()) == 200


def test_missing_trained_artifacts_stop_startup_instead_of_serving_a_fixture(tmp_path, monkeypatch):
    """A config naming a trained variant whose files are absent must raise at startup. Falling back
    to the packaged fixture under a trained label would silently misreport what is being served."""
    import json

    from evidence_search.api import create_app

    cfg = tmp_path / "variants.json"
    cfg.write_text(
        json.dumps(
            {
                "schema": 1,
                "corpus": str(tmp_path / "no_such_corpus.jsonl"),
                "data_version": "scifact",
                "encoders": {},
                "rerankers": {},
                "variants": {"A": {"mode": "bm25", "label": "A", "fallback": []}},
                "aliases": {},
            }
        )
    )
    monkeypatch.setenv("EVIDENCE_VARIANTS_CONFIG", str(cfg))
    with pytest.raises((FileNotFoundError, RuntimeError, ValueError)) as e:
        create_app()
    assert "no_such_corpus" in str(e.value) or "not found" in str(e.value).lower()
