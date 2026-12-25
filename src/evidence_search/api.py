"""FastAPI service: one process, models/indexes loaded once at startup.

Operational behaviour (all bounded and visible):
  * at most MAX_CONCURRENCY searches run at once; at most MAX_QUEUE wait; beyond that -> 429.
  * TIMEOUT_S bounds queue wait plus execution for the whole request (504). A worker owns its slot
    until its thread really ends, so timeouts and disconnects cannot pile up inference work.
  * `auto` uses the frozen selection manifest (else BM25, marked provisional). If its chosen
    variant is unavailable or its worker fails, it degrades along the variant's fallback chain and
    says so (fallback_reason); each fallback attempt is admitted like a new request and shares the
    original deadline. An explicitly requested mode/variant that is unavailable fails with 503 and
    is never replaced by another model.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import psutil
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from .admission import Admission, Overloaded
from .loader import FIXTURE_PACKAGE_DIR, load_registry
from .metrics_registry import Metrics
from .service import ModeUnavailable
from .types import MAX_QUERY_CHARS, MAX_TOP_K, MIN_TOP_K, InvalidRequest
from .variants import VariantRegistry

FIXTURE_DIR = FIXTURE_PACKAGE_DIR
STATIC_DIR = Path(__file__).parent / "static"


class SearchRequest(BaseModel):
    query: str = Field(max_length=MAX_QUERY_CHARS, examples=["effects of sleep on memory"])
    mode: str = Field(default="auto", pattern="^(bm25|dense|hybrid|rerank|auto)$")
    variant: str | None = Field(default=None, max_length=16, pattern="^[A-Za-z0-9_]+$")
    top_k: int = Field(default=5, ge=MIN_TOP_K, le=MAX_TOP_K)
    client: str = Field(default="api", pattern="^(api|ui_compare|bench)$")


class ResultModel(BaseModel):
    id: str
    title: str
    snippet: str
    rank: int
    scores: dict[str, float]
    source_ranks: dict[str, int]


class SearchResponse(BaseModel):
    request_id: str
    pipeline: str
    requested_mode: str
    requested_variant: str
    actual_variant: str
    checkpoint_fingerprint: str
    data_version: str
    model_version: str
    provisional: bool
    fallback_reason: str | None = None
    timings_ms: dict[str, float]
    results: list[ResultModel]


class FeedbackRequest(BaseModel):
    request_id: str = Field(max_length=64)
    doc_id: str = Field(max_length=64)
    rank: int = Field(ge=1, le=MAX_TOP_K)
    label: str = Field(pattern="^(relevant|not_relevant)$")
    consent: bool


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _find_report() -> Path | None:
    for cand in (os.environ.get("EVIDENCE_REPORT"), "docs/report.md"):
        if cand and Path(cand).is_file():
            return Path(cand)
    return None


def create_app(
    corpus_path: str | os.PathLike | None = None,
    data_version: str | None = None,
    registry: VariantRegistry | None = None,
) -> FastAPI:
    registry = registry or load_registry(corpus_path, data_version)
    is_fixture = registry.is_fixture
    data_version, model_version = registry.data_version, registry.model_version

    selection = {"auto_mode": "bm25", "validated": False}
    sel_path = Path(os.environ.get("EVIDENCE_SELECTION", "artifacts/serving/selection.json"))
    if sel_path.exists() and not is_fixture:
        selection = json.loads(sel_path.read_text(encoding="utf-8"))
    if os.environ.get("EVIDENCE_AUTO_MODE"):  # benchmark-only override
        selection = {"auto_mode": os.environ["EVIDENCE_AUTO_MODE"], "validated": False}

    max_conc, max_queue = _env_int("MAX_CONCURRENCY", 2), _env_int("MAX_QUEUE", 8)
    timeout_s = float(os.environ.get("TIMEOUT_S", 5))
    fb_dir = Path(os.environ.get("EVIDENCE_FEEDBACK_DIR", "feedback"))
    admin = os.environ.get("EVIDENCE_ENABLE_ADMIN") == "1"
    metrics = Metrics()
    adm = Admission(max_conc, max_queue)
    faults: dict = {"worker_error": set()}  # only ever mutated by the admin endpoint below

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        adm.shutdown()

    app = FastAPI(title="Evidence Search", version="0.3.0", lifespan=lifespan)
    proc = psutil.Process()
    app.state.registry = registry
    app.state.admission = adm
    first = registry.resolve("A") or next(iter(registry.variants.values()))
    app.state.searcher = first.searcher  # kept for tests and tools that poke the main searcher

    @app.get("/health/live")
    def live() -> dict:
        return {"status": "live"}

    @app.get("/health/ready")
    def ready():
        modes = sorted(registry.available_modes())
        ok = bool(modes)  # any configured variant can serve (a subset such as E alone is valid)
        return JSONResponse(
            {
                "status": "ready" if ok else "not_ready",
                "modes": modes,
                "variants": [v.name for v in registry.variants.values() if v.available],
                "data_version": data_version,
                "model_version": model_version,
                "fixture_demo": is_fixture,
            },
            status_code=200 if ok else 503,
        )

    @app.get("/v1/variants")
    def variants_meta():
        auto_target = registry.resolve(selection.get("auto_mode", "bm25"))
        return {
            "profile": registry.profile,
            "fixture_demo": is_fixture,
            "data_version": data_version,
            "model_version": model_version,
            "auto": {
                "variant": auto_target.name if auto_target else None,
                "validated": bool(selection.get("validated", False)),
            },
            "variants": registry.describe(),
            "limits": {"max_concurrency": max_conc, "max_queue": max_queue, "timeout_s": timeout_s},
        }

    @app.get("/metrics", response_class=PlainTextResponse)
    def prom() -> str:
        metrics.set("es_queue_depth", adm.waiting)
        metrics.set("es_inflight", adm.inflight)
        metrics.set("es_inflight_peak", adm.peak_inflight)
        metrics.set("es_process_rss_bytes", proc.memory_info().rss)
        metrics.set(f'es_model_info{{version="{model_version}"}}', 1)
        return metrics.render()

    @app.get("/")
    def home():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/report", response_class=PlainTextResponse)
    def report():
        rp = _find_report()
        if rp is None:
            raise HTTPException(404, detail={"error": "report_not_available"})
        return rp.read_text(encoding="utf-8")

    @app.get("/v1/examples")
    def examples():
        p = STATIC_DIR / ("examples_fixture.json" if is_fixture else "examples.json")
        data = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"examples": []}
        return {**data, "profile": registry.profile}

    def work(variant, req: SearchRequest):
        if variant.name in faults["worker_error"]:  # isolated local drill / tests only
            raise RuntimeError("injected worker fault")
        return variant.searcher.search(req.query, req.top_k, mode=variant.mode)

    @app.post("/v1/search", response_model=SearchResponse)
    async def search(req: SearchRequest) -> SearchResponse:
        t_req = time.perf_counter()
        deadline = t_req + timeout_s
        request_id = uuid.uuid4().hex

        def fail(status: int, error: str, **extra):
            metrics.inc("es_requests_total", mode=req.mode, status=str(status), client=req.client)
            raise HTTPException(status, detail={"error": error, "request_id": request_id, **extra})

        if req.variant and req.mode != "auto":
            fail(422, "invalid_request", message="give either mode or variant, not both")
        explicit = req.variant is not None or req.mode != "auto"
        requested = req.variant or req.mode
        provisional = False
        if req.variant:
            head = registry.variants.get(req.variant)
            if head is None:
                fail(422, "unknown_variant", variant=req.variant, allowed=registry.names())
        elif req.mode == "auto":
            head = registry.resolve(selection.get("auto_mode", "bm25"))
            provisional = not selection.get("validated", False)
        else:
            head = registry.resolve(req.mode)
            if head is None:
                fail(503, "mode_unavailable", mode=req.mode, reason=f"{req.mode} not configured")
        attempt = [head.name]
        if not explicit:
            attempt += [n for n in head.fallback if n in registry.variants]
        reasons: list[str] = []
        out, used, queue_ms = None, None, 0.0
        for i, name in enumerate(attempt):
            v = registry.variants[name]
            reason = None
            if not v.available:
                reason = f"{name} unavailable"
            else:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    fail(504, "timeout", mode=v.mode, stage="before_admission")
                t_q = time.perf_counter()
                try:
                    await adm.acquire(remaining)
                except Overloaded:
                    fail(429, "overloaded", retry_after_s=1)
                except asyncio.TimeoutError:
                    fail(504, "timeout", mode=v.mode, stage="queue")
                queue_ms += (time.perf_counter() - t_q) * 1000
                submitted = False
                try:  # no await between acquire and submit: the permit cannot leak
                    fut = adm.submit(lambda v=v: work(v, req))
                    submitted = True
                finally:
                    if not submitted:
                        adm.release()
                try:
                    out = await asyncio.wait_for(
                        asyncio.shield(fut), max(0.001, deadline - time.perf_counter())
                    )
                    used = v
                    break
                except asyncio.TimeoutError:
                    fail(504, "timeout", mode=v.mode, stage="execution")
                except InvalidRequest as exc:
                    fail(422, "invalid_request", message=str(exc))
                except ModeUnavailable:
                    reason = f"{name} unavailable"
                except Exception as exc:  # worker failure -> visible degradation (auto only)
                    metrics.inc("es_worker_errors_total", variant=name)
                    reason = f"{name} failed: {type(exc).__name__}"
            if explicit or i == len(attempt) - 1:
                fail(503, "mode_unavailable", mode=v.mode, variant=name, reason=reason)
            reasons.append(reason)
            metrics.inc("es_fallbacks_total", frm=name, to=attempt[i + 1])
        total = (time.perf_counter() - t_req) * 1000
        metrics.inc("es_requests_total", mode=req.mode, status="200", client=req.client)
        metrics.inc("es_variant_requests_total", variant=used.name, status="200")
        metrics.observe("es_request_ms", total, mode=used.mode, client=req.client)
        for stage, ms in out.timings_ms.items():
            metrics.observe("es_stage_ms", ms, mode=used.mode, stage=stage)
        return SearchResponse(
            request_id=request_id,
            pipeline=used.mode,
            requested_mode=req.mode,
            requested_variant=requested if explicit else "auto",
            actual_variant=used.name,
            checkpoint_fingerprint=used.short_fingerprint,
            data_version=data_version,
            model_version=model_version,
            provisional=provisional and req.mode == "auto" and not req.variant,
            fallback_reason="; ".join(reasons) or None,
            timings_ms={**out.timings_ms, "queue_wait": queue_ms, "total": total},
            results=[
                ResultModel(
                    id=r.doc_id,
                    title=r.title,
                    snippet=r.snippet,
                    rank=r.rank,
                    scores=r.scores,
                    source_ranks=r.source_ranks,
                )
                for r in out.results
            ],
        )

    @app.post("/v1/feedback", status_code=202)
    def feedback(fb: FeedbackRequest):
        if not fb.consent:
            raise HTTPException(400, detail={"error": "consent_required"})
        try:
            fb_dir.mkdir(parents=True, exist_ok=True)
            with open(fb_dir / "feedback.jsonl", "a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "ts": time.time(),
                            "request_id": fb.request_id,
                            "doc_id": fb.doc_id,
                            "rank": fb.rank,
                            "label": fb.label,
                            "model_version": model_version,
                        }
                    )
                    + "\n"
                )
        except OSError as exc:  # never claim "recorded" when nothing was written
            raise HTTPException(
                503, detail={"error": "feedback_not_stored", "reason": type(exc).__name__}
            ) from exc
        metrics.inc("es_feedback_total", label=fb.label)
        return {"status": "recorded"}

    if admin:

        @app.post("/admin/fault")
        def fault(body: dict):
            """Local drills and tests only (needs EVIDENCE_ENABLE_ADMIN=1; off by default)."""
            if "reranker" in body:
                for s in registry.all_searchers():
                    s.reranker_enabled = body["reranker"] != "down"
            if "worker_error" in body:
                faults["worker_error"] = {n for n in body["worker_error"] if n in registry.variants}
            return {
                "reranker_enabled": all(s.reranker_enabled for s in registry.all_searchers()),
                "worker_error": sorted(faults["worker_error"]),
            }

    return app
