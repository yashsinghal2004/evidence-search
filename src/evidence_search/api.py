"""FastAPI service: one process, models/indexes loaded once at startup.

Operational behaviour (all bounded and visible):
  * at most MAX_CONCURRENCY searches run at once; at most MAX_QUEUE wait; beyond that -> 429.
  * each search has a TIMEOUT_S budget -> 504; the worker slot is only freed when its thread ends,
    so timeouts cannot pile up unbounded inference work.
  * `auto` uses the frozen selection manifest (else BM25, marked provisional). If its chosen
    pipeline fails, it degrades to a simpler pipeline and says so (fallback_reason). An explicitly
    requested unavailable mode fails with 503 instead.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from pathlib import Path

import psutil
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from .corpus import load_corpus
from .metrics_registry import Metrics
from .service import ModeUnavailable, Searcher
from .types import MAX_QUERY_CHARS, MAX_TOP_K, MIN_TOP_K, InvalidRequest

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "tiny"
STATIC_DIR = Path(__file__).parent / "static"
FALLBACK_CHAIN = {"rerank": ["hybrid", "bm25"], "hybrid": ["bm25"], "dense": ["bm25"], "bm25": []}


class SearchRequest(BaseModel):
    query: str = Field(max_length=MAX_QUERY_CHARS, examples=["effects of sleep on memory"])
    mode: str = Field(default="auto", pattern="^(bm25|dense|hybrid|rerank|auto)$")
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


def load_searcher_from_env(corpus_path: Path) -> tuple[Searcher, str]:
    docs = load_corpus(corpus_path)
    dense = encoder = reranker = None
    model_version = "bm25-only"
    index_dir = os.environ.get("EVIDENCE_INDEX")
    if index_dir:  # refuse stale/mismatched indexes at startup
        from .dense import DenseIndex, Encoder, make_spec

        encoder = Encoder(
            os.environ.get("EVIDENCE_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        )
        dense = DenseIndex.load(Path(index_dir), make_spec(docs, encoder))
        model_version = f"dense:{encoder.revision[:12]}"
    if os.environ.get("EVIDENCE_RERANKER") == "1":
        from .rerank import CrossEncoder

        reranker = CrossEncoder()
        model_version += f"+ce:{reranker.revision[:8]}"
    depth = _env_int("EVIDENCE_RERANK_DEPTH", 20)
    return Searcher(docs, dense, encoder, reranker, depth), model_version


def create_app(
    corpus_path: str | os.PathLike | None = None, data_version: str | None = None
) -> FastAPI:
    corpus_path = Path(
        corpus_path or os.environ.get("EVIDENCE_CORPUS") or FIXTURE_DIR / "corpus.jsonl"
    )
    is_fixture = corpus_path.resolve().parent == FIXTURE_DIR.resolve()
    data_version = (
        data_version
        or os.environ.get("EVIDENCE_DATA_VERSION")
        or ("offline-fixture-tiny" if is_fixture else corpus_path.parent.name)
    )
    searcher, model_version = load_searcher_from_env(corpus_path)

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
    sem = asyncio.Semaphore(max_conc)
    state = {"waiting": 0, "inflight": 0}
    app = FastAPI(title="Evidence Search", version="0.2.0")
    proc = psutil.Process()
    app.state.searcher = searcher

    @app.get("/health/live")
    def live() -> dict:
        return {"status": "live"}

    @app.get("/health/ready")
    def ready():
        modes = sorted(searcher.available_modes)
        ok = "bm25" in modes
        return JSONResponse(
            {
                "status": "ready" if ok else "not_ready",
                "modes": modes,
                "data_version": data_version,
                "model_version": model_version,
                "fixture_demo": is_fixture,
            },
            status_code=200 if ok else 503,
        )

    @app.get("/metrics", response_class=PlainTextResponse)
    def prom() -> str:
        metrics.set("es_queue_depth", state["waiting"])
        metrics.set("es_inflight", state["inflight"])
        metrics.set("es_process_rss_bytes", proc.memory_info().rss)
        metrics.set(f'es_model_info{{version="{model_version}"}}', 1)
        return metrics.render()

    @app.get("/")
    def home():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/report", response_class=PlainTextResponse)
    def report():
        rp = Path("docs/report.md")
        if not rp.exists():
            raise HTTPException(404, detail={"error": "report_not_generated"})
        return rp.read_text(encoding="utf-8")

    @app.get("/v1/examples")
    def examples():
        p = STATIC_DIR / "examples.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"examples": []}

    def _resolve(requested: str) -> tuple[str, bool]:
        if requested == "auto":
            return selection.get("auto_mode", "bm25"), not selection.get("validated", False)
        return requested, False

    async def _run(req: SearchRequest, mode: str):
        loop = asyncio.get_running_loop()
        fut = loop.run_in_executor(None, lambda: searcher.search(req.query, req.top_k, mode=mode))
        fut.add_done_callback(
            lambda _f: (sem.release(), state.__setitem__("inflight", state["inflight"] - 1))
        )
        return await asyncio.wait_for(asyncio.shield(fut), timeout_s)

    @app.post("/v1/search", response_model=SearchResponse)
    async def search(req: SearchRequest) -> SearchResponse:
        t_req = time.perf_counter()
        request_id = uuid.uuid4().hex
        chosen, provisional = _resolve(req.mode)
        explicit = req.mode != "auto"

        def fail(status: int, error: str, **extra):
            metrics.inc("es_requests_total", mode=req.mode, status=str(status), client=req.client)
            raise HTTPException(status, detail={"error": error, "request_id": request_id, **extra})

        if state["inflight"] >= max_conc and state["waiting"] >= max_queue:
            fail(429, "overloaded", retry_after_s=1)
        state["waiting"] += 1
        await sem.acquire()
        state["waiting"] -= 1
        state["inflight"] += 1
        attempt = [chosen, *([] if explicit else FALLBACK_CHAIN.get(chosen, []))]
        fallback_reason, out, used = None, None, None
        for i, mode in enumerate(attempt):
            if mode not in searcher.available_modes:
                reason = f"{mode} unavailable"
            else:
                try:
                    out = await _run(req, mode)  # releases the slot itself when its thread ends
                    used = mode
                    break
                except asyncio.TimeoutError:
                    fail(504, "timeout", mode=mode)  # slot freed by the worker callback
                except InvalidRequest as exc:
                    fail(422, "invalid_request", message=str(exc))
                except ModeUnavailable:
                    reason = f"{mode} unavailable"
                except Exception as exc:  # model failure -> visible degradation for auto
                    reason = f"{mode} failed: {type(exc).__name__}"
            if explicit or i == len(attempt) - 1:
                sem.release()
                state["inflight"] -= 1
                fail(503, "mode_unavailable", mode=mode, reason=reason)
            fallback_reason = reason
            metrics.inc("es_fallbacks_total", frm=mode, to=attempt[i + 1])
            # the failed attempt may have held no thread; re-acquire a slot for the next attempt
            sem.release()
            state["inflight"] -= 1
            await sem.acquire()
            state["inflight"] += 1
        total = (time.perf_counter() - t_req) * 1000
        metrics.inc("es_requests_total", mode=req.mode, status="200", client=req.client)
        metrics.observe("es_request_ms", total, mode=used, client=req.client)
        for stage, ms in out.timings_ms.items():
            metrics.observe("es_stage_ms", ms, mode=used, stage=stage)
        return SearchResponse(
            request_id=request_id,
            pipeline=used,
            requested_mode=req.mode,
            data_version=data_version,
            model_version=model_version,
            provisional=provisional and req.mode == "auto",
            fallback_reason=fallback_reason,
            timings_ms={**out.timings_ms, "total": total},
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
        metrics.inc("es_feedback_total", label=fb.label)
        return {"status": "recorded"}

    if admin:

        @app.post("/admin/fault")
        def fault(body: dict):
            searcher.reranker_enabled = body.get("reranker") != "down"
            return {"reranker_enabled": searcher.reranker_enabled}

    return app
