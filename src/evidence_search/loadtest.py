"""HTTP load test of the real server (validation queries only, top_k=10, no result cache).

One server process per configuration (so peak RSS is attributable). The load generator runs on
the SAME host, which inflates tail latency a little; this is recorded in the run config."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import httpx
import psutil

from . import resolve, runs
from .pipeline import dev_data

PORT = 8765


def configs() -> dict:
    """name -> (env, mode requested); E uses the manifest-selected D1 epoch (historical: 1)."""
    m, i = resolve.retriever_paths("D1", resolve.load_manifest())
    e = {"EVIDENCE_MODEL": str(m), "EVIDENCE_INDEX": str(i)}
    return {
        "bm25": ({}, "bm25"),
        "hybrid_E": (e, "hybrid"),
        "rerank_E_d20": (
            {**e, "EVIDENCE_RERANKER": "1", "EVIDENCE_RERANK_DEPTH": "20"},
            "rerank",
        ),
    }


def start_server(extra_env: dict) -> subprocess.Popen:
    env = {
        **os.environ,
        "EVIDENCE_CORPUS": "artifacts/data/scifact/corpus.jsonl",
        "EVIDENCE_DATA_VERSION": "scifact",
        "HF_HUB_OFFLINE": "1",
        "TIMEOUT_S": "30",
        "MAX_CONCURRENCY": "2",
        "MAX_QUEUE": "16",
        "EVIDENCE_ENABLE_ADMIN": "1",
        "EVIDENCE_SELECTION": "none",
        **extra_env,
    }
    p = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "--factory",
            "evidence_search.api:create_app",
            "--port",
            str(PORT),
            "--log-level",
            "warning",
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return p


def tree_stats(p: psutil.Process) -> tuple[float, int]:
    """(cpu seconds, rss bytes) summed over the server and its children (the venv python.exe
    is a launcher that spawns the real interpreter)."""
    procs = [p, *p.children(recursive=True)]
    cpu = sum(x.cpu_times().user + x.cpu_times().system for x in procs)
    return cpu, sum(x.memory_info().rss for x in procs)


def wait_ready(timeout=240) -> float:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if httpx.get(f"http://127.0.0.1:{PORT}/health/ready", timeout=2).status_code == 200:
                return time.time() - t0
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    raise TimeoutError("server did not become ready")


async def drive(
    queries: list[str], mode: str, concurrency: int, seconds: float, seed: int, warmup: int = 0
):
    url = f"http://127.0.0.1:{PORT}/v1/search"
    rng = random.Random(seed)
    records: list[dict] = []
    deadline = time.perf_counter() + seconds
    counter = {"n": 0}

    async def worker(client: httpx.AsyncClient):
        while (time.perf_counter() < deadline) if not warmup else (counter["n"] < warmup):
            counter["n"] += 1
            q = queries[rng.randrange(len(queries))]
            t = time.perf_counter()
            try:
                r = await client.post(
                    url,
                    json={"query": q["text"], "mode": mode, "top_k": 10, "client": "bench"},
                    timeout=60,
                )
                body = r.json() if r.status_code == 200 else {}
                rec = {
                    "qid": q["id"],
                    "status": r.status_code,
                    "ms": (time.perf_counter() - t) * 1000,
                    "pipeline": body.get("pipeline"),
                    "fallback": body.get("fallback_reason"),
                    "server_ms": body.get("timings_ms", {}).get("total"),
                    "ids": [d["id"] for d in body.get("results", [])],
                }
            except httpx.HTTPError as exc:
                rec = {
                    "qid": q["id"],
                    "status": -1,
                    "ms": (time.perf_counter() - t) * 1000,
                    "error": type(exc).__name__,
                }
            records.append(rec)

    async with httpx.AsyncClient() as client:
        await asyncio.gather(*[worker(client) for _ in range(concurrency)])
    return records


def summarize(recs: list[dict], seconds: float) -> dict:
    ok = [r for r in recs if r["status"] == 200 and not r.get("fallback")]
    lat = sorted(r["ms"] for r in ok)
    pct = lambda p: lat[min(len(lat) - 1, int(p * len(lat)))] if lat else None  # noqa: E731
    return {
        "n_total": len(recs),
        "n_ok_no_fallback": len(ok),
        "non_2xx": sum(1 for r in recs if r["status"] != 200),
        "timeouts_or_conn_errors": sum(1 for r in recs if r["status"] in (-1, 504)),
        "fallbacks": sum(1 for r in recs if r.get("fallback")),
        "p50_ms": pct(0.50),
        "p95_ms": pct(0.95),
        "p99_ms": pct(0.99),
        "rps_ok": len(ok) / seconds,
        "small_sample_warning": len(ok) < 100,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["run", "drill"])
    p.add_argument("--configs", default="bm25,hybrid_E,rerank_E_d20")
    p.add_argument("--concurrency", default="1,4")
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--repeats", type=int, default=3)
    a = p.parse_args(argv)
    queries, _ = dev_data()
    rng = random.Random(42)
    shuffled = queries[:]
    rng.shuffle(shuffled)
    cfg = {
        "cmd": a.cmd,
        "configs": a.configs,
        "concurrency": a.concurrency,
        "seconds_per_run": a.seconds,
        "repeats": a.repeats,
        "n_queries": len(queries),
        "top_k": 10,
        "warmup_requests": 30,
        "load_generator_on_server_host": True,
        "server": "uvicorn 1 process, MAX_CONCURRENCY=2, MAX_QUEUE=16, TIMEOUT_S=30",
        "result_cache": "none implemented",
        "cpu_count": psutil.cpu_count(),
        "ram_gb": psutil.virtual_memory().total / 2**30,
    }
    rd = runs.new_run_dir(f"loadtest-{a.cmd}", cfg)
    if a.cmd == "drill":
        return drill(rd, shuffled)
    out = {}
    for name in a.configs.split(","):
        env, mode = configs()[name]
        srv = start_server(env)
        try:
            cold = wait_ready()
            ps = psutil.Process(srv.pid)
            asyncio.run(drive(shuffled, mode, 1, 0, 1, warmup=30))
            out[name] = {"cold_start_s": cold, "mode": mode, "runs": {}}
            peak = 0
            for c in [int(x) for x in a.concurrency.split(",")]:
                for rep in range(a.repeats):
                    cpu0, _ = tree_stats(ps)
                    recs = asyncio.run(drive(shuffled, mode, c, a.seconds, 100 + rep))
                    cpu1, rss = tree_stats(ps)
                    peak = max(peak, rss)
                    s = summarize(recs, a.seconds)
                    s["server_cpu_seconds"] = cpu1 - cpu0
                    out[name]["runs"][f"c{c}_rep{rep}"] = s
                    with open(rd / f"raw_{name}_c{c}_rep{rep}.jsonl", "w") as fh:
                        fh.writelines(json.dumps(r) + "\n" for r in recs)
                    print(
                        name,
                        f"c={c} rep={rep}",
                        {k: (round(v, 1) if isinstance(v, float) else v) for k, v in s.items()},
                        flush=True,
                    )
            out[name]["peak_rss_mb"] = peak / 2**20
            metrics = httpx.get(f"http://127.0.0.1:{PORT}/metrics", timeout=5).text
            (rd / f"metrics_{name}.prom").write_text(metrics)
        finally:
            srv.terminate()
            srv.wait(timeout=20)
        runs.write_json(rd / "summary.json", out)
    print("run dir:", rd)
    return 0


def drill(rd: Path, queries: list[dict]) -> int:
    env, _ = configs()["rerank_E_d20"]
    srv = start_server({**env, "EVIDENCE_AUTO_MODE": "rerank"})
    log = {}
    try:
        wait_ready()
        base = f"http://127.0.0.1:{PORT}"
        asyncio.run(drive(queries, "rerank", 1, 0, 1, warmup=5))
        log["healthy_rerank"] = summarize(asyncio.run(drive(queries, "rerank", 1, 20, 7)), 20)
        httpx.post(f"{base}/admin/fault", json={"reranker": "down"})
        log["down_auto"] = summarize(asyncio.run(drive(queries, "auto", 1, 10, 8)), 10)
        explicit = asyncio.run(drive(queries, "rerank", 1, 0, 9, warmup=5))
        log["down_explicit_rerank_statuses"] = sorted({r["status"] for r in explicit})
        httpx.post(f"{base}/admin/fault", json={"reranker": "up"})
        log["recovered_rerank"] = summarize(asyncio.run(drive(queries, "rerank", 1, 20, 10)), 20)
        log["metrics_fallbacks"] = [
            ln
            for ln in httpx.get(f"{base}/metrics").text.splitlines()
            if ln.startswith("es_fallbacks_total")
        ]
    finally:
        srv.terminate()
        srv.wait(timeout=20)
    runs.write_json(rd / "drill.json", log)
    print(json.dumps(log, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
