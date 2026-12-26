"""Searcher: the single retrieval entry point shared by CLI, evaluation and API."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .bm25 import BM25Index
from .cache import BoundedCache, make_key
from .fusion import RRF_K, rrf
from .types import Document, SearchResult, make_snippet, validate_query, validate_top_k

FIRST_STAGE_DEPTH = 100


class ModeUnavailable(RuntimeError):
    def __init__(self, mode: str):
        super().__init__(f"mode {mode!r} is not available in this build")
        self.mode = mode


@dataclass
class SearchOutput:
    pipeline: str
    results: list[SearchResult]
    timings_ms: dict[str, float] = field(default_factory=dict)


class Searcher:
    """bm25 always; dense / hybrid when a DenseIndex + Encoder are supplied."""

    def __init__(
        self,
        docs: list[Document],
        dense=None,
        encoder=None,
        reranker=None,
        rerank_depth: int = 20,
        bm25: BM25Index | None = None,
    ):
        self.docs = {d.id: d for d in docs}
        self.bm25 = bm25 or BM25Index(docs)  # callers may share one index across variants
        self.dense, self.encoder = dense, encoder
        self.reranker, self.rerank_depth = reranker, rerank_depth
        self.reranker_enabled = True  # runtime switch used by failure drills
        # optional exact-match caches; None = off (the default, so evaluation is never affected)
        self.embed_cache: BoundedCache | None = None
        self.result_cache: BoundedCache | None = None
        self.cache_scope = ""

    def enable_caches(self, scope: str, embed_size=1024, result_size=1024, ttl_s=600.0, clock=None):
        kw = {"clock": clock} if clock else {}
        self.embed_cache = BoundedCache(embed_size, ttl_s, **kw)
        self.result_cache = BoundedCache(result_size, ttl_s, **kw)
        self.cache_scope = scope

    def disable_caches(self) -> None:
        self.embed_cache = self.result_cache = None

    def cache_stats(self) -> dict:
        return {
            "embedding": self.embed_cache.stats() if self.embed_cache else None,
            "result": self.result_cache.stats() if self.result_cache else None,
        }

    @property
    def available_modes(self) -> set[str]:
        modes = {"bm25"} | ({"dense", "hybrid"} if self.dense and self.encoder else set())
        if self.reranker and self.reranker_enabled and "hybrid" in modes:
            modes.add("rerank")
        return modes

    # --- ranking core (no top_k cap: evaluation uses depth 100) ---
    def rank(self, query: str, mode: str, depth: int) -> tuple[list[dict], dict[str, float]]:
        """Returns [{id, scores, source_ranks}] best-first and stage timings in ms."""
        if mode not in self.available_modes:
            raise ModeUnavailable(mode)
        if mode == "rerank":
            return self._rank_rerank(query, depth)
        timings: dict[str, float] = {}
        stages: dict[str, list[tuple[str, float]]] = {}
        if mode in ("bm25", "hybrid"):
            t = time.perf_counter()
            stages["bm25"] = self.bm25.search(
                query, FIRST_STAGE_DEPTH if mode == "hybrid" else depth
            )
            timings["bm25"] = (time.perf_counter() - t) * 1000
        if mode in ("dense", "hybrid"):
            t = time.perf_counter()
            qv = None
            ekey = None
            if self.embed_cache is not None:
                ekey = make_key("emb", self.cache_scope, query)
                hit, qv = self.embed_cache.get(ekey)
                timings["cache_lookup"] = (
                    timings.get("cache_lookup", 0.0) + (time.perf_counter() - t) * 1000
                )
                if not hit:
                    qv = None
            if qv is None:
                t = time.perf_counter()
                qv = self.encoder.encode([query])[0]
                if ekey is not None:
                    self.embed_cache.put(ekey, qv)
            timings["encode"] = (time.perf_counter() - t) * 1000
            t = time.perf_counter()
            stages["dense"] = self.dense.search_vec(
                qv, FIRST_STAGE_DEPTH if mode == "hybrid" else depth
            )
            timings["dense_search"] = (time.perf_counter() - t) * 1000
        if mode == "hybrid":
            t = time.perf_counter()
            fused = rrf({k: [d for d, _ in v] for k, v in stages.items()}, RRF_K, depth)
            timings["fuse"] = (time.perf_counter() - t) * 1000
            order = [d for d, _ in fused]
            fused_score = dict(fused)
        else:
            (only,) = stages.values()
            order = [d for d, _ in only]
            fused_score = {}
        score_maps = {k: dict(v) for k, v in stages.items()}
        rank_maps = {k: {d: i for i, (d, _) in enumerate(v, 1)} for k, v in stages.items()}
        rows = []
        for d in order:
            scores = {k: m[d] for k, m in score_maps.items() if d in m}
            if fused_score:
                scores["rrf"] = fused_score[d]
            rows.append(
                {
                    "id": d,
                    "scores": scores,
                    "source_ranks": {k: m[d] for k, m in rank_maps.items() if d in m},
                }
            )
        return rows, timings

    def _rank_rerank(self, query: str, depth: int):
        rows, timings = self.rank(query, "hybrid", FIRST_STAGE_DEPTH)
        ids = [r["id"] for r in rows]
        t = time.perf_counter()
        n = min(self.rerank_depth, len(ids))
        scores = self.reranker.score(query, [self.docs[d] for d in ids[:n]])
        timings["rerank"] = (time.perf_counter() - t) * 1000
        from .rerank import rerank_ids

        by_id = {r["id"]: r for r in rows}
        new_order = rerank_ids(ids, scores, n)
        ce = dict(zip(ids[:n], (float(x) for x in scores), strict=True))
        out = []
        for d in new_order[:depth]:
            r = by_id[d]
            r = {"id": d, "scores": dict(r["scores"]), "source_ranks": dict(r["source_ranks"])}
            r["source_ranks"]["hybrid"] = ids.index(d) + 1
            if d in ce:
                r["scores"]["cross_encoder"] = ce[d]
            out.append(r)
        return out, timings

    def search(self, query: str, top_k: int = 10, mode: str = "bm25") -> SearchOutput:
        query = validate_query(query)
        top_k = validate_top_k(top_k)
        rkey = None
        if self.result_cache is not None:
            t = time.perf_counter()
            rkey = make_key("res", self.cache_scope, mode, top_k, query)
            hit, cached = self.result_cache.get(rkey)
            if hit:
                cached.timings_ms = {"cache_lookup": (time.perf_counter() - t) * 1000}
                return cached
            lookup_ms = (time.perf_counter() - t) * 1000
        rows, timings = self.rank(query, mode, top_k)
        if rkey is not None:
            timings["cache_lookup"] = timings.get("cache_lookup", 0.0) + lookup_ms
        results = []
        for rank, r in enumerate(rows[:top_k], 1):
            doc = self.docs[r["id"]]
            results.append(
                SearchResult(
                    doc_id=r["id"],
                    title=doc.title,
                    snippet=make_snippet(doc.text),
                    rank=rank,
                    scores=r["scores"],
                    source_ranks=r["source_ranks"],
                )
            )
        out = SearchOutput(pipeline=mode, results=results, timings_ms=timings)
        if rkey is not None:
            self.result_cache.put(rkey, out)
        return out
