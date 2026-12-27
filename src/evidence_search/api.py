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
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from .admission import Admission, Overloaded
from .loader import FIXTURE_PACKAGE_DIR, load_registry
from .metrics_registry import Metrics
from .rag import engine as rag_engine
from .rag import generators as rag_gen
from .rag import passages as rag_passages
from .rag import policy as rag_policy
from .rag import query as rag_query
from .rag import select as rag_select
from .rag.limits import RateLimiter, TokenCeiling
from .rag.nli import NliSupportVerifier, verifier_from_env
from .rag.schema import AnswerRequest, AnswerResponse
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
    generator=None,
    verifier=None,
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
        app.state.answer_admission.shutdown()

    app = FastAPI(title="Evidence Search", version="0.3.0", lifespan=lifespan)
    proc = psutil.Process()
    app.state.registry = registry
    app.state.admission = adm
    first = registry.resolve("A") or next(iter(registry.variants.values()))
    app.state.searcher = first.searcher  # kept for tests and tools that poke the main searcher

    cache_on = (
        os.environ.get("EVIDENCE_CACHE") == "1"
    )  # off by default; see docs/caching_decision.md
    if cache_on:
        scopes: dict[int, list[str]] = {}
        for v in registry.variants.values():
            scopes.setdefault(id(v.searcher), []).append(v.short_fingerprint)
        for s_ in registry.all_searchers():
            scope = "|".join(sorted(scopes.get(id(s_), []))) + f"|{data_version}|{model_version}"
            s_.enable_caches(
                scope,
                _env_int("EVIDENCE_CACHE_EMBED_SIZE", 1024),
                _env_int("EVIDENCE_CACHE_RESULT_SIZE", 1024),
                float(os.environ.get("EVIDENCE_CACHE_TTL_S", 600)),
            )

    @app.get("/v1/cache/stats")
    def cache_stats():
        return {
            "enabled": cache_on,
            "searchers": [s_.cache_stats() for s_ in registry.all_searchers()],
        }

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

    # ------------------------------------------------------------------ answers
    docs_by_id = getattr(first.searcher, "docs", None) or {}  # test stubs may carry no documents
    snapshot = rag_passages.snapshot_id(docs_by_id.values()) if docs_by_id else "none"
    provider = generator if generator is not None else rag_gen.ProviderGenerator.from_env()
    check = verifier or verifier_from_env()
    if isinstance(check, NliSupportVerifier):
        check.warm()  # a missing or broken model then fails closed per request, with a reason
    extractive = rag_gen.ExtractiveGenerator(rag_gen.DocFreq(docs_by_id.values()))
    answer_adm = Admission(_env_int("ANSWER_CONCURRENCY", 1), _env_int("ANSWER_QUEUE", 2))
    answer_timeout = float(os.environ.get("ANSWER_TIMEOUT_S", 20))
    limiter = RateLimiter(_env_int("ANSWER_RATE_PER_MIN", 0))
    ceiling = TokenCeiling(_env_int("EVIDENCE_TOKEN_CEILING", 0))
    if provider is not None and hasattr(provider, "timeout_s"):
        # the provider must give up before the answer deadline, or the deadline fires first and
        # the model keeps running unobserved: leave one second of headroom
        provider.timeout_s = max(1.0, min(provider.timeout_s, answer_timeout - 1.0))
    if provider is not None and hasattr(provider, "ceiling"):
        provider.ceiling = ceiling  # reserve-before-dispatch + settle happen inside the provider
    gen_state = {"enabled": provider is not None}
    approved = os.environ.get("EVIDENCE_APPROVED_SNAPSHOT")  # separately controlled approval
    if approved and Path(approved).is_file():
        approved = json.loads(Path(approved).read_text(encoding="utf-8")).get("snapshot")
    snapshot_ok = approved is None or approved == snapshot
    app.state.answer_admission = answer_adm
    app.state.provider = provider
    _shutdown_answer = answer_adm.shutdown
    lim = rag_engine.Limits(max_provider_attempts=_env_int("ANSWER_MAX_ATTEMPTS", 3))
    # --- opt-in retrieval-side options (all default off; each was measured before it is offered)
    multi_n = max(0, min(_env_int("EVIDENCE_MULTI_QUERY", 0), 3))
    rewriter = rag_query.ProviderRewriter.from_provider(provider)
    if rewriter is not None:
        rewriter.timeout_s = max(1.0, min(5.0, answer_timeout / 4))
    sel_mode = os.environ.get("EVIDENCE_PASSAGE_SELECTION", "lexical")
    ce = getattr(first.searcher, "reranker", None) if sel_mode == "cross-encoder" else None
    sel_relevance = rag_select.cross_encoder_relevance(ce) if ce is not None else None
    sel_label = "cross_encoder" if sel_relevance else "lexical"
    mmr_lambda = float(os.environ.get("EVIDENCE_PASSAGE_MMR") or 0) or None
    overlap = max(0, min(_env_int("EVIDENCE_PASSAGE_OVERLAP", 0), 2))

    @app.get("/v1/answer/config")
    def answer_config():
        return {
            "modes": ["extractive"] + (["generated"] if provider is not None else []),
            "generation_enabled": bool(gen_state["enabled"] and provider is not None),
            "generator": None if provider is None else {"id": provider.id, "kind": provider.kind},
            "verifier": {"id": check.id, "kind": check.kind, "reviewed": bool(check.reviewed)},
            "policy_version": rag_policy.POLICY_VERSION,
            "prompt_version": getattr(provider, "prompt_version", None) or rag_gen.PROMPT_VERSION,
            "schema_version": rag_gen.SCHEMA_VERSION,
            "snapshot": snapshot,
            "snapshot_approved": snapshot_ok,
            "fixture_demo": is_fixture,
            "limits": {
                "answer_concurrency": answer_adm.max_concurrency,
                "answer_queue": answer_adm.max_queue,
                "timeout_s": answer_timeout,
                "provider_timeout_s": getattr(provider, "timeout_s", None),
                "max_provider_attempts": lim.max_provider_attempts,
            },
        }

    def blocked(request_id: str, status_code: int, reason: str, message: str):
        metrics.inc("es_answer_total", status="blocked", mode="none", reason=reason)
        body = AnswerResponse(
            request_id=request_id, status="blocked", mode="none", reason=reason, message=message
        )
        return JSONResponse(body.model_dump(), status_code=status_code)

    @app.post("/v1/answer", response_model=AnswerResponse)
    async def answer(req: AnswerRequest, request: Request):
        return await run_answer(req, request)

    async def run_answer(req: AnswerRequest, request: Request, emit=None):
        """Shared by /v1/answer and /v1/answer/stream; `emit(event, data)` reports stages."""
        t_req = time.perf_counter()
        request_id = uuid.uuid4().hex
        caller = request.client.host if request.client else "local"
        question = req.question.strip()
        if not docs_by_id:
            return blocked(request_id, 503, "no_corpus", "No documents are loaded for answering.")
        if (
            not snapshot_ok
        ):  # unapproved or changed corpus: this route stays off, search is unaffected
            return blocked(
                request_id,
                503,
                "snapshot_not_approved",
                "The loaded corpus does not match the approved snapshot.",
            )
        if not question:
            return blocked(request_id, 422, "empty_question", "Ask a non-blank question.")
        history = [h.strip() for h in req.history if h.strip()]
        # a personal-medical turn earlier in the conversation keeps the follow-up out of scope too
        verdict = rag_policy.check_scope(" ".join([*history, question]))
        if not verdict.allowed:
            metrics.inc("es_answer_total", status="declined_out_of_scope", mode="none", reason="-")
            return AnswerResponse(
                request_id=request_id,
                status="declined_out_of_scope",
                mode="none",
                reason=verdict.code,
                message=verdict.message,
            )
        if not limiter.allow(caller):
            return blocked(request_id, 429, "rate_limited", "Too many answer requests; slow down.")
        if req.mode == "generated" and ceiling.exhausted():
            return blocked(request_id, 429, "token_ceiling", "The token budget is used up.")
        try:
            await answer_adm.acquire(max(0.001, answer_timeout - (time.perf_counter() - t_req)))
        except Overloaded:
            return blocked(request_id, 429, "overloaded", "Answer capacity is full; retry shortly.")
        except asyncio.TimeoutError:
            return blocked(request_id, 504, "timeout", "Waited too long for answer capacity.")
        # The permit is returned in the worker's own finally; retrieval below runs on the search
        # pool, so answer work can never take search permits for longer than a search.
        held = True
        try:
            t_ret = time.perf_counter()
            query, q_method, extra_queries = question, "none", []
            if history or multi_n:  # blocking rewriter calls run off the event loop
                query, q_method = await asyncio.to_thread(
                    rag_query.condense, question, history, rewriter
                )
                if multi_n:
                    extra_queries = await asyncio.to_thread(
                        rag_query.variants, query, rewriter, multi_n
                    )

            def search_req(text: str) -> SearchRequest:
                return SearchRequest(
                    query=text,
                    mode="auto",
                    variant=req.variant,
                    top_k=5,
                    client="ui_compare" if req.client == "ui" else "api",
                )

            sres = await search(search_req(query))
            ranked = [[r.id for r in sres.results]]
            for extra in extra_queries:  # multi-query: same retriever, fused with RRF
                ranked.append([r.id for r in (await search(search_req(extra))).results])
            doc_ids = rag_query.fuse_rankings(ranked, 5)
            retrieval_ms = (time.perf_counter() - t_ret) * 1000
            pm = await asyncio.to_thread(
                lambda: rag_passages.build_passage_map(
                    query,
                    doc_ids,
                    docs_by_id,
                    snapshot,
                    max_passages=req.max_passages,
                    relevance=sel_relevance,
                    mmr_lambda=mmr_lambda,
                    overlap=overlap,
                )
            )
            retrieval = {
                "requested_variant": sres.requested_variant,
                "actual_variant": sres.actual_variant,
                "fallback_reason": sres.fallback_reason,
                "data_version": sres.data_version,
                "model_version": sres.model_version,
                "checkpoint_fingerprint": sres.checkpoint_fingerprint,
                "index_snapshot": snapshot,
                "provisional": sres.provisional,
                "query_method": q_method,  # none | rules | llm
                "query_variants": len(extra_queries),
                "passage_selection": sel_label,
            }
            base = {
                "cache_lookup": sres.timings_ms.get("cache_lookup"),
                "retrieval": retrieval_ms,
                "search_queue_wait": sres.timings_ms.get("queue_wait"),
                "reranking": sres.timings_ms.get("rerank"),
            }
            if emit is not None:
                emit(
                    "retrieval",
                    {
                        "request_id": request_id,
                        "retrieval": retrieval,
                        "sources": [s.model_dump() for s in rag_engine.sources_of(pm)],
                    },
                )
            use_provider = req.mode == "generated"
            unavailable = None
            if use_provider and (provider is None or not gen_state["enabled"]):
                unavailable = (
                    "generator_not_configured" if provider is None else "generator_disabled"
                )
            fallback_note = None

            def job(gen, label):
                return rag_engine.compose(
                    query,
                    pm,
                    gen,
                    check,
                    request_id=request_id,
                    mode_label=label,
                    limits=lim,
                    retrieval=retrieval,
                    base_timings=dict(base),
                )

            async def run(gen, label, wait_s):
                """Submit one answer job on the permit we hold; the worker then owns it."""
                nonlocal held
                fut = answer_adm.submit(lambda: job(gen, label))
                held = False
                return await asyncio.wait_for(asyncio.shield(fut), max(0.001, wait_s))

            def left() -> float:
                return answer_timeout - (time.perf_counter() - t_req)

            resp = None
            if unavailable is None:
                gen, label = (provider, "generated") if use_provider else (extractive, "extractive")
                if use_provider and provider.kind == "test_double":
                    label = "test_double"
                try:
                    resp = await run(gen, label, left())
                    if use_provider and resp.status == "generator_unavailable":
                        unavailable = resp.reason or "generator_unavailable"
                    elif (
                        use_provider
                        and req.fallback_on_abstain
                        and resp.status == "insufficient_evidence"
                        and resp.reason in ("no_answer_in_passages", "no_supported_claims")
                    ):
                        # the model found nothing it could support; the verbatim extractive
                        # answer gets the same checks and is shown under its own label
                        try:
                            if not held:
                                await answer_adm.acquire(2.0)
                                held = True
                            alt = await run(extractive, "extractive", min(10.0, max(1.0, left())))
                            if alt.status in ("answered", "conflicting_evidence"):
                                alt.mode, alt.reason = "extractive_fallback", "generator_abstained"
                                alt.message = (
                                    "The generator found no supported claim; these are verbatim "
                                    "extractive sentences, not generated text."
                                )
                                resp = alt
                                fallback_note = "abstain_fallback"
                        except (Overloaded, asyncio.TimeoutError):
                            pass
                except asyncio.TimeoutError:
                    unavailable = "timeout"
            if unavailable is not None:
                resp = None
                if req.allow_extractive_fallback:
                    try:
                        if not held:
                            await answer_adm.acquire(2.0)
                            held = True
                        resp = await run(extractive, "extractive", 10.0)
                        resp.mode = "extractive_fallback"
                        resp.reason = unavailable
                        resp.message = (
                            f"The generator was unavailable ({unavailable}); these are verbatim "
                            "extractive sentences, not generated text."
                        )
                        fallback_note = "fallback"
                    except (Overloaded, asyncio.TimeoutError):
                        resp = None
                if resp is None:
                    resp = AnswerResponse(
                        request_id=request_id,
                        status="generator_unavailable",
                        mode="source_only",
                        reason=unavailable,
                        message="Generation is unavailable. The retrieved passages are listed "
                        "instead; search still works.",
                        sources=rag_engine.sources_of(pm),
                        retrieval=retrieval,
                        timings_ms={**base, "generation": None, "verification": None},
                        guardrails={"offered_passages": len(pm)},
                    )
            if not hasattr(provider, "ceiling"):  # providers settle their own reservations
                ceiling.add(resp.usage)
            resp.timings_ms["total"] = (time.perf_counter() - t_req) * 1000
            metrics.inc(
                "es_answer_total", status=resp.status, mode=resp.mode, reason=fallback_note or "-"
            )
            metrics.observe("es_answer_ms", resp.timings_ms["total"], mode=resp.mode)
            g_ = resp.guardrails or {}
            for why, n_ in (g_.get("invalid_reasons") or {}).items():
                for _ in range(n_):
                    metrics.inc("es_answer_invalid_reference_total", reason=why)
            for _ in range(int(g_.get("unsupported_suppressed") or 0)):
                metrics.inc("es_answer_unsupported_suppressed_total")
            for _ in range(int(g_.get("verifier_errors") or 0)):
                metrics.inc("es_answer_verifier_errors_total")
            for stage in ("generation", "verification"):
                if resp.timings_ms.get(stage) is not None:
                    metrics.observe("es_answer_stage_ms", resp.timings_ms[stage], stage=stage)
            return resp
        finally:
            if held:
                answer_adm.release()

    def _sse(event: str, data) -> str:
        return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=True)}\n\n"

    @app.post("/v1/answer/stream")
    async def answer_stream(req: AnswerRequest, request: Request):
        """Server-sent events in stages: `retrieval` (the sources, as soon as they are chosen),
        then each VERIFIED claim, then `done`. Generated text is never streamed token by token:
        a claim is shown only after it has passed the citation and support checks."""
        queue: asyncio.Queue = asyncio.Queue()

        async def worker():
            try:
                res = await run_answer(req, request, lambda ev, d: queue.put_nowait((ev, d)))
            except Exception as exc:  # noqa: BLE001 - never leak the message
                queue.put_nowait(("error", {"error": type(exc).__name__}))
                res = None
            queue.put_nowait(("__result__", res))

        task = asyncio.create_task(worker())
        task.add_done_callback(lambda t: t.cancelled() or t.exception())

        async def events():
            yield _sse("status", {"stage": "started"})
            while True:
                ev, data = await queue.get()
                if ev == "__result__":
                    res = data
                    break
                yield _sse(ev, data)
            if isinstance(res, JSONResponse):
                yield _sse("blocked", {"http_status": res.status_code, **json.loads(res.body)})
            elif res is not None:
                for c in res.claims:
                    yield _sse("claim", c.model_dump())
                for d in res.disagreements:
                    yield _sse("disagreement", d.model_dump())
                yield _sse("done", res.model_dump(exclude={"claims", "disagreements", "sources"}))

        return StreamingResponse(
            events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
        )

    if admin:

        @app.post("/admin/generation")
        def generation_switch(body: dict):
            """Recovery drill: disable generation, restore only after a canary validates."""
            action = body.get("action")
            if action == "disable":
                gen_state["enabled"] = False
            elif action == "restore":
                ok, why = rag_engine.canary(provider, check)
                gen_state["enabled"] = bool(ok)
                return {"enabled": gen_state["enabled"], "canary": why}
            return {"enabled": gen_state["enabled"]}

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
