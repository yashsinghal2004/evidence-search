"""Fair HTTP benchmark of serving variants on VALIDATION queries (never test labels).

One fresh server process per variant (so memory and caches cannot leak between configurations),
same host, same requests, same settings, top_k=10, no result cache. For each variant:
  cold start -> first request -> 30 warm-up requests -> concurrency 1 and 4, three timed runs each.
Every response is checked: the server must report the requested variant and its checkpoint
fingerprint, and the returned ids must equal the offline ranking of the same variant. Anything else
(wrong model, fallback, mismatching ids, non-200) is a failure and is never counted as a success.

  python -m evidence_search.servebench run --wiring           # short wiring check
  python -m evidence_search.servebench run                    # full run (about 35 minutes)
  python -m evidence_search.servebench drill                  # failure drill
  python -m evidence_search.servebench report --run <dir>     # validation-only comparison report
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import random
import socket
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil

from . import runs

CONFIG = Path("configs/variants.scifact.json")
TOP_K = 10
P95_BUDGET_MS = 500.0
MAX_FAIL_RATE = 0.01
TOLERANCE = 0.01
WARMUP = 30


def percentile(sorted_vals: list[float], p: float) -> float | None:
    if not sorted_vals:
        return None
    return sorted_vals[min(len(sorted_vals) - 1, int(p * len(sorted_vals)))]


def summarize(recs: list[dict], elapsed_s: float) -> dict:
    """Latency percentiles over SUCCESSFUL requests only; failures are counted, never hidden."""
    ok = [r for r in recs if r["ok"]]
    lat = sorted(r["ms"] for r in ok)
    return {
        "n_total": len(recs),
        "n_ok": len(ok),
        "non_200": sum(1 for r in recs if r["status"] != 200),
        "fallbacks": sum(1 for r in recs if r.get("fallback")),
        "wrong_variant": sum(1 for r in recs if r["status"] == 200 and not r.get("variant_ok")),
        "id_mismatch": sum(
            1 for r in recs if r["status"] == 200 and r.get("variant_ok") and not r.get("ids_ok")
        ),
        "p50_ms": percentile(lat, 0.50),
        "p95_ms": percentile(lat, 0.95),
        "p99_ms": percentile(lat, 0.99),
        "mean_ms": statistics.mean(lat) if lat else None,
        "elapsed_s": elapsed_s,
        "rps_ok": len(ok) / elapsed_s if elapsed_s else 0.0,
        "small_sample_warning": len(ok) < 100,
    }


class RssSampler(threading.Thread):
    """Samples process-tree RSS every `period` seconds for the whole server lifetime."""

    def __init__(self, pid: int, period: float = 0.5):
        super().__init__(daemon=True)
        self.proc, self.period = psutil.Process(pid), period
        self.samples: list[tuple[float, int]] = []
        self._halt = threading.Event()

    def run(self) -> None:
        while not self._halt.is_set():
            try:
                tree = [self.proc, *self.proc.children(recursive=True)]
                self.samples.append((time.time(), sum(p.memory_info().rss for p in tree)))
            except psutil.Error:
                pass
            self._halt.wait(self.period)

    def peak_between(self, t0: float, t1: float) -> int | None:
        vals = [v for t, v in self.samples if t0 <= t <= t1]
        return max(vals) if vals else None

    def stop(self) -> None:
        self._halt.set()
        self.join(timeout=5)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_server(variant: str, config: Path, port: int, extra_env: dict | None = None):
    env = {
        **os.environ,
        "EVIDENCE_VARIANTS_CONFIG": str(config),
        "EVIDENCE_VARIANTS": variant,
        "EVIDENCE_DATA_VERSION": "scifact",
        "EVIDENCE_SELECTION": "none",
        "HF_HUB_OFFLINE": "1",
        "TIMEOUT_S": "30",
        "MAX_CONCURRENCY": "2",
        "MAX_QUEUE": "16",
        **(extra_env or {}),
    }
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "--factory",
        "evidence_search.api:create_app",
        "--port",
        str(port),
        "--log-level",
        "warning",
    ]
    return subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def stop_server(proc: subprocess.Popen) -> None:
    """Stop only the process tree this module started."""
    try:
        parent = psutil.Process(proc.pid)
        kids = parent.children(recursive=True)
    except psutil.Error:
        kids = []
    proc.terminate()
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()
    for k in kids:
        try:
            k.terminate()
        except psutil.Error:
            pass


def wait_ready(base: str, timeout: float = 300) -> float:
    import httpx

    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if httpx.get(f"{base}/health/ready", timeout=2).status_code == 200:
                return time.time() - t0
        except httpx.HTTPError:
            pass
        time.sleep(0.25)
    raise TimeoutError("server did not become ready")


async def drive(base, queries, variant, expect, concurrency, seconds, seed, count=None):
    """Closed-loop load: `concurrency` workers issue requests until the deadline (or `count`
    requests in total). Returns (records, elapsed seconds INCLUDING draining in-flight work)."""
    import httpx

    rng = random.Random(seed)
    recs: list[dict] = []
    issued = {"n": 0}
    t_start = time.perf_counter()
    deadline = t_start + seconds

    async def worker(client):
        while True:
            if count is not None:
                if issued["n"] >= count:
                    return
            elif time.perf_counter() >= deadline:
                return
            issued["n"] += 1
            q = queries[rng.randrange(len(queries))]
            t = time.perf_counter()
            try:
                r = await client.post(
                    f"{base}/v1/search",
                    json={
                        "query": q["text"],
                        "variant": variant,
                        "top_k": TOP_K,
                        "client": "bench",
                    },
                    timeout=60,
                )
                ms = (time.perf_counter() - t) * 1000
                b = r.json() if r.status_code == 200 else {}
                ids = [d["id"] for d in b.get("results", [])]
                variant_ok = (
                    r.status_code == 200
                    and b.get("actual_variant") == variant
                    and b.get("checkpoint_fingerprint") == expect["fingerprint"]
                )
                ids_ok = ids == expect["rankings"][q["id"]][:TOP_K]
                recs.append(
                    {
                        "qid": q["id"],
                        "status": r.status_code,
                        "ms": ms,
                        "variant_ok": variant_ok,
                        "ids_ok": ids_ok,
                        "fallback": b.get("fallback_reason"),
                        "server_ms": b.get("timings_ms", {}).get("total"),
                        "ok": r.status_code == 200
                        and variant_ok
                        and ids_ok
                        and not b.get("fallback_reason"),
                    }
                )
            except httpx.HTTPError as exc:
                recs.append(
                    {
                        "qid": q["id"],
                        "status": -1,
                        "ms": (time.perf_counter() - t) * 1000,
                        "variant_ok": False,
                        "ids_ok": False,
                        "ok": False,
                        "error": type(exc).__name__,
                    }
                )

    async with httpx.AsyncClient() as client:
        await asyncio.gather(*[worker(client) for _ in range(concurrency)])
    return recs, time.perf_counter() - t_start


def offline_rankings(config: Path, variants: list[str], queries: list[dict]) -> tuple[dict, dict]:
    """Rankings (depth 100) of every variant through the shared loader, in this process."""
    from .loader import load_registry

    reg = load_registry(config_path=config, only=variants)
    out, fps = {}, {}
    for name in variants:
        v = reg.get(name)
        t0 = time.perf_counter()
        out[name] = {
            q["id"]: [r["id"] for r in v.searcher.rank(q["text"], v.mode, 100)[0]] for q in queries
        }
        fps[name] = v.short_fingerprint
        print(
            f"offline {name}: {len(queries)} queries in {time.perf_counter() - t0:.0f}s", flush=True
        )
    return out, fps


def host_info() -> dict:
    b = psutil.sensors_battery()
    info = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_logical": psutil.cpu_count(),
        "cpu_physical": psutil.cpu_count(logical=False),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "ram_available_gb_at_start": round(psutil.virtual_memory().available / 2**30, 1),
        "power": {"on_battery": not b.power_plugged, "percent": b.percent} if b else "unavailable",
        "load_generator": "same host, same machine as the server (inflates tails slightly)",
    }
    if sys.platform == "win32":
        try:
            info["power_plan"] = subprocess.run(
                ["powercfg", "/getactivescheme"], capture_output=True, text=True, timeout=10
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return info


def validation_queries() -> list[dict]:
    from .pipeline import dev_data

    queries, _ = dev_data()
    shuffled = queries[:]
    random.Random(42).shuffle(shuffled)
    return shuffled


def cmd_run(a) -> int:
    import httpx

    variants = [v.strip() for v in a.variants.split(",")]
    queries = validation_queries()
    wiring = a.wiring
    cfg = {
        "split": "validation",
        "variants": variants,
        "top_k": TOP_K,
        "n_queries": len(queries),
        "mode": "wiring" if wiring else "full",
        "warmup_requests": 10 if wiring else WARMUP,
        "concurrency": [1] if wiring else [int(x) for x in a.concurrency.split(",")],
        "seconds_per_run": 8 if wiring else a.seconds,
        "repeats": 1 if wiring else a.repeats,
        "server": "uvicorn, 1 process per variant, MAX_CONCURRENCY=2, MAX_QUEUE=16, TIMEOUT_S=30",
        "result_cache": "none implemented",
        "variants_config": str(a.config),
        "seed": 42,
        "rule": {
            "p95_budget_ms_c1": P95_BUDGET_MS,
            "max_fail_or_fallback": MAX_FAIL_RATE,
            "tolerance_ndcg10": TOLERANCE,
        },
    }
    rd = runs.new_run_dir("serving-wiring" if wiring else "serving-benchmark", cfg, run_id=a.run_id)
    runs.write_json(rd / "host.json", host_info())
    print("run dir:", rd, flush=True)
    if a.reuse_offline:  # same weights + same queries: skip the slow offline pass (stale => every request fails visibly)
        src = Path(a.reuse_offline)
        rankings = json.loads((src / "offline_rankings.json").read_text(encoding="utf-8"))
        fps = json.loads((src / "offline_fingerprints.json").read_text(encoding="utf-8"))
        missing = [v for v in variants if v not in rankings]
        if missing:
            raise SystemExit(f"{src} has no offline rankings for {missing}")
        cfg["offline_rankings_reused_from"] = src.name
        runs.write_json(rd / "config.json", cfg)
    else:
        rankings, fps = offline_rankings(a.config, variants, queries)
    runs.write_json(rd / "offline_rankings.json", rankings)
    runs.write_json(rd / "offline_fingerprints.json", fps)
    summary: dict = {}
    for name in variants:
        port = free_port()
        base = f"http://127.0.0.1:{port}"
        t_spawn = time.time()
        proc = start_server(name, a.config, port)
        sampler = None
        try:
            sampler = RssSampler(proc.pid)
            sampler.start()
            cold = wait_ready(base)
            meta = httpx.get(f"{base}/v1/variants", timeout=10).json()
            expect = {"fingerprint": fps[name], "rankings": rankings[name]}
            if [v["name"] for v in meta["variants"] if v["available"]] != [name]:
                raise RuntimeError(f"server for {name} exposes {meta['variants']}")
            first, _ = asyncio.run(drive(base, queries, name, expect, 1, 0, 1, count=1))
            warm, _ = asyncio.run(
                drive(base, queries, name, expect, 1, 0, 2, count=cfg["warmup_requests"])
            )
            entry = {
                "cold_start_s": cold,
                "first_request_ms": first[0]["ms"],
                "first_request_ok": first[0]["ok"],
                "warmup_ok": sum(r["ok"] for r in warm),
                "warmup_n": len(warm),
                "rss_after_warmup_mb": (sampler.samples[-1][1] / 2**20)
                if sampler.samples
                else None,
                "runs": {},
            }
            for c in cfg["concurrency"]:
                for rep in range(cfg["repeats"]):
                    t0 = time.time()
                    cpu0 = sum(
                        p.cpu_times().user + p.cpu_times().system
                        for p in [
                            psutil.Process(proc.pid),
                            *psutil.Process(proc.pid).children(recursive=True),
                        ]
                    )
                    recs, elapsed = asyncio.run(
                        drive(base, queries, name, expect, c, cfg["seconds_per_run"], 100 + rep)
                    )
                    t1 = time.time()
                    cpu1 = sum(
                        p.cpu_times().user + p.cpu_times().system
                        for p in [
                            psutil.Process(proc.pid),
                            *psutil.Process(proc.pid).children(recursive=True),
                        ]
                    )
                    s = summarize(recs, elapsed)
                    s["sampled_peak_rss_mb"] = (sampler.peak_between(t0, t1) or 0) / 2**20
                    s["server_cpu_seconds"] = cpu1 - cpu0
                    entry["runs"][f"c{c}_rep{rep}"] = s
                    (rd / f"raw_{name}_c{c}_rep{rep}.jsonl").write_text(
                        "".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8"
                    )
                    print(
                        name,
                        f"c={c} rep={rep}",
                        {k: (round(v, 1) if isinstance(v, float) else v) for k, v in s.items()},
                        flush=True,
                    )
            entry["sampled_peak_rss_mb"] = max(v for _, v in sampler.samples) / 2**20
            entry["rss_samples"] = len(sampler.samples)
            entry["torch_threads_note"] = "torch default intra-op threads (not overridden)"
            (rd / f"metrics_{name}.prom").write_text(
                httpx.get(f"{base}/metrics", timeout=10).text, encoding="utf-8"
            )
            summary[name] = entry
        finally:
            if sampler:
                sampler.stop()
            stop_server(proc)
        runs.write_json(rd / "summary.json", summary)
        print(f"{name} done in {time.time() - t_spawn:.0f}s", flush=True)
    print("run dir:", rd)
    return 0


def cmd_drill(a) -> int:
    """Failure drill: (1) mode unavailable, (2) genuine worker exception inside the worker thread,
    each repeated; afterwards the server must still be healthy with all counters at zero."""
    import httpx

    queries = validation_queries()
    variants = ["A", "E", "F"]
    rankings, fps = offline_rankings(a.config, variants, queries[:20])
    cfg = {
        "drill": "unavailable mode + injected worker exception",
        "variants": variants,
        "seed": 42,
    }
    rd = runs.new_run_dir("failure-drill", cfg, run_id=a.run_id)
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    proc = start_server(
        ",".join(variants),
        a.config,
        port,
        {"EVIDENCE_ENABLE_ADMIN": "1", "EVIDENCE_AUTO_MODE": "F", "MAX_CONCURRENCY": "2"},
    )
    log: dict = {}
    try:
        wait_ready(base)

        def post(body):
            return httpx.post(f"{base}/v1/search", json=body, timeout=60)

        def fault(body):
            httpx.post(f"{base}/admin/fault", json=body, timeout=10)

        def counters():
            m = httpx.get(f"{base}/metrics", timeout=10).text
            return {
                ln.split()[0]: float(ln.split()[1])
                for ln in m.splitlines()
                if ln.startswith(("es_inflight ", "es_queue_depth "))
            }

        q = [x["text"] for x in queries[:20]]
        r = post({"query": q[0], "mode": "auto", "top_k": 10}).json()
        log["healthy_auto"] = {"actual": r["actual_variant"], "fallback": r["fallback_reason"]}
        fault({"reranker": "down"})  # unavailable mode
        autos = [post({"query": t, "mode": "auto", "top_k": 10}).json() for t in q[:10]]
        log["unavailable_auto"] = {
            "actual": sorted({x["actual_variant"] for x in autos}),
            "reasons": sorted({x["fallback_reason"] for x in autos}),
        }
        log["unavailable_explicit_F_statuses"] = sorted(
            {post({"query": t, "variant": "F"}).status_code for t in q[:5]}
        )
        fault(
            {"reranker": "up", "worker_error": ["F"]}
        )  # genuine exception inside the worker thread
        autos = [post({"query": t, "mode": "auto", "top_k": 10}).json() for t in q[:20]]
        log["worker_error_auto"] = {
            "actual": sorted({x["actual_variant"] for x in autos}),
            "reasons": sorted({x["fallback_reason"] for x in autos}),
            "n": len(autos),
        }
        log["worker_error_explicit_F_statuses"] = sorted(
            {post({"query": t, "variant": "F"}).status_code for t in q[:20]}
        )
        log["counters_after_failures"] = counters()
        log["ready_after_failures"] = httpx.get(f"{base}/health/ready", timeout=10).status_code
        fault({"worker_error": []})
        rec = [post({"query": t, "variant": "F", "top_k": 10}).json() for t in q[:5]]
        log["recovered_F"] = {
            "actual": sorted({x["actual_variant"] for x in rec}),
            "ids_match_offline": all(
                [d["id"] for d in x["results"]] == rankings["F"][qq["id"]][:10]
                for x, qq in zip(rec, queries[:5], strict=True)
            ),
        }
        log["counters_final"] = counters()
        m = httpx.get(f"{base}/metrics", timeout=10).text
        log["metrics_fallbacks"] = [
            ln for ln in m.splitlines() if ln.startswith("es_fallbacks_total")
        ]
        log["metrics_worker_errors"] = [
            ln for ln in m.splitlines() if ln.startswith("es_worker_errors_total")
        ]
    finally:
        stop_server(proc)
    runs.write_json(rd / "drill.json", log)
    print(json.dumps(log, indent=1))
    return 0


def _med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def decide(summary: dict, quality: dict) -> dict:
    """Pre-registered rule (docs/experiment_plan.md): P95 < budget at c=1 and < 1% failures or
    fallbacks, then the fastest variant within TOLERANCE nDCG@10 of the best ELIGIBLE one."""
    rows = []
    for name, s in summary.items():
        c1 = [r for k, r in s["runs"].items() if k.startswith("c1_")]
        n = sum(r["n_total"] for r in c1)
        bad = sum(r["n_total"] - r["n_ok"] for r in c1)
        p95 = _med(r["p95_ms"] for r in c1)
        eligible_reasons = []
        if p95 is None or p95 >= P95_BUDGET_MS:
            eligible_reasons.append(
                f"P95 {p95:.0f} ms >= {P95_BUDGET_MS:.0f} ms budget at c=1"
                if p95
                else "no successful requests"
            )
        if n == 0 or bad / n >= MAX_FAIL_RATE:
            eligible_reasons.append(f"failure/fallback/mismatch rate {bad}/{n}")
        rows.append(
            {
                "variant": name,
                "val_ndcg10": quality[name],
                "p95_ms_c1_median": p95,
                "n_requests_c1": n,
                "bad_requests_c1": bad,
                "eligible": not eligible_reasons,
                "excluded_because": eligible_reasons,
            }
        )
    elig = [r for r in rows if r["eligible"]]
    chosen = None
    if elig:
        best = max(r["val_ndcg10"] for r in elig)
        near = [r for r in elig if best - r["val_ndcg10"] <= TOLERANCE]
        chosen = min(near, key=lambda r: r["p95_ms_c1_median"])["variant"]
    return {"rows": rows, "chosen": chosen}


def _per_run_rows(summary: dict) -> list[str]:
    rows = []
    for name, s in summary.items():
        for c in (1, 4):
            runs = [r for k, r in sorted(s["runs"].items()) if k.startswith(f"c{c}_")]
            if runs:
                p95 = ", ".join(f"{r['p95_ms']:.0f}" for r in runs)
                ok = ", ".join(str(r["n_ok"]) for r in runs)
                rows.append(f"| {name} | {c} | {p95} | {ok} |")
    return rows


def cmd_report(a) -> int:
    from .metrics import evaluate
    from .pipeline import dev_data

    rd = Path(a.run)
    cfg = json.loads((rd / "config.json").read_text(encoding="utf-8"))
    summary = json.loads((rd / "summary.json").read_text(encoding="utf-8"))
    rank = json.loads((rd / "offline_rankings.json").read_text(encoding="utf-8"))
    host = json.loads((rd / "host.json").read_text(encoding="utf-8"))
    env = json.loads((rd / "environment.json").read_text(encoding="utf-8"))
    _, qrels = dev_data()
    quality = {v: evaluate(qrels, r) for v, r in rank.items()}
    hist = {"A": 0.7084201030628933, "E": 0.655283804859136, "F": 0.6872610198390627, "G": 0.7090}
    d = decide(summary, {v: q["nDCG@10"] for v, q in quality.items()})
    full = cfg["mode"] == "full"
    L = [
        "# Serving benchmark on validation queries (A, E, F, G)",
        "",
        f"_Run `{rd.name}`. Validation split only (121 held-out training queries); the official test set was not read. "
        f"Mode: **{cfg['mode']}**. This report is separate from the historical frozen decision and does not change it._",
        "",
        "## Conditions",
        f"- Host: {host['processor']}, {host['cpu_physical']} cores / {host['cpu_logical']} threads, {host['ram_gb']} GB RAM, {host['platform']}",
        f"- Power at start: {host['power']}"
        + (f"; {host['power_plan']}" if host.get("power_plan") else ""),
        f"- Server: {cfg['server']}; one fresh process per variant; load generator on the same host; no result cache; top_k={cfg['top_k']}",
        f"- Per variant: cold start, first request, {cfg['warmup_requests']} warm-up requests, concurrency {cfg['concurrency']}, "
        f"{cfg['repeats']} run(s) x {cfg['seconds_per_run']} s; throughput uses elapsed time including drain",
        f"- Packages: torch {env['packages'].get('torch')}, transformers {env['packages'].get('transformers')}, "
        f"sentence-transformers {env['packages'].get('sentence-transformers')}, python {env['python']}; git {str(env['git_revision'])[:10]} (dirty: {env['git_dirty']})",
        "- A response counts as a success only if status is 200, the server reports the requested variant and the expected checkpoint fingerprint, "
        "no fallback occurred, and the returned ids equal the offline ranking of that variant.",
        "",
        "## Quality (offline, validation, same code path as serving) and latency",
        "| variant | val nDCG@10 (fresh) | historical val nDCG@10 | P50 ms c=1 | P95 ms c=1 | P99 ms c=1 | ok req/s c=1 | P95 ms c=4 | ok req/s c=4 | n ok c=1 | cold start s | sampled peak RSS MiB |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, s in summary.items():
        c1 = [r for k, r in s["runs"].items() if k.startswith("c1_")]
        c4 = [r for k, r in s["runs"].items() if k.startswith("c4_")]
        f = lambda v, nd=0: "n/a" if v is None else f"{v:.{nd}f}"  # noqa: E731
        L.append(
            f"| {name} | {quality[name]['nDCG@10']:.4f} | {hist.get(name, float('nan')):.4f} | {f(_med(r['p50_ms'] for r in c1))} | "
            f"{f(_med(r['p95_ms'] for r in c1))} | {f(_med(r['p99_ms'] for r in c1))} | {f(_med(r['rps_ok'] for r in c1), 2)} | "
            f"{f(_med(r['p95_ms'] for r in c4)) if c4 else 'n/a'} | {f(_med(r['rps_ok'] for r in c4), 2) if c4 else 'n/a'} | "
            f"{sum(r['n_ok'] for r in c1)}{' (small sample)' if any(r['small_sample_warning'] for r in c1) else ''} | "
            f"{s['cold_start_s']:.1f} | {s['sampled_peak_rss_mb']:.0f} |"
        )
    L += [
        "",
        "Latency columns are the median over the repeated runs of each run's percentile; "
        "'small sample' flags runs with fewer than 100 successful requests, where P95/P99 are weak estimates.",
        "",
        "### How to read the latency numbers",
        "- **Aggregation:** each 60 s run yields its own P50/P95/P99 over that run's successful requests; the table shows the "
        "median of the per-run values across the repeats (the per-run values are listed below). A P95 is not pooled across runs.",
        "- **Concurrency:** closed-loop clients, one request in flight per client. At c=1 the server is never queued; at c=4 the "
        f"server admits at most the configured concurrency ({cfg['server']}), so c=4 latencies include queue wait.",
        "- **Sample counts:** A and E have thousands of successful requests per level. F and G are about 0.5 requests per second, "
        "so each 60 s run has roughly 30-50 successes: their P95 rests on the slowest one or two requests per run and the P99 on "
        "essentially the maximum. Treat F and G tails as indicative, not precise.",
        "- **Same host:** the load generator ran on the machine under test, which inflates tails slightly. This is one laptop; "
        "nothing here describes other hardware or production traffic.",
        "- **Do not compare across experiments:** these latencies are over HTTP on validation queries. The FAISS study "
        "measures index-only search on a different corpus and encoder; neither implies a speedup of the other.",
        "",
        "| variant | c | per-run P95 ms | per-run successful requests |",
        "|---|---|---|---|",
        *_per_run_rows(summary),
        "",
    ]
    L += [
        "## Failures and wrong-model responses",
        "| variant | requests | non-200 | fallbacks | wrong variant/fingerprint | id mismatch vs offline |",
        "|---|---|---|---|---|---|",
    ]
    for name, s in summary.items():
        rs = s["runs"].values()
        L.append(
            f"| {name} | {sum(r['n_total'] for r in rs)} | {sum(r['non_200'] for r in rs)} | {sum(r['fallbacks'] for r in rs)} | "
            f"{sum(r['wrong_variant'] for r in rs)} | {sum(r['id_mismatch'] for r in rs)} |"
        )
    L += [
        "",
        "## Selection rule applied to these numbers (validation only)",
        f"Rule (from docs/experiment_plan.md): P95 < {P95_BUDGET_MS:.0f} ms at concurrency 1 and < {MAX_FAIL_RATE:.0%} failures or fallbacks; "
        f"then the fastest variant within {TOLERANCE} absolute nDCG@10 of the best eligible one.",
        "",
    ]
    for r in d["rows"]:
        L.append(
            f"- **{r['variant']}**: nDCG@10 {r['val_ndcg10']:.4f}, P95(c=1) {r['p95_ms_c1_median']:.0f} ms, "
            + ("eligible" if r["eligible"] else "EXCLUDED: " + "; ".join(r["excluded_because"]))
        )
    L += [
        "",
        f"**Result of the rule on this run: {d['chosen'] or 'no eligible variant'}**"
        + ("" if full else " (wiring run: too short to count as evidence)"),
        "",
        "Not measured here (kept separate): B (pretrained dense) and D1 (fine-tuned dense) were not benchmarked over HTTP in this run. "
        "The historical frozen decision (BM25) and the historical test report are unchanged.",
        "",
    ]
    out = Path(a.out)
    out.write_text("\n".join(L), encoding="utf-8")
    runs.write_json(rd / "decision.json", {"decision": d, "fresh_validation_quality": quality})
    print("wrote", out)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("cmd", choices=["run", "drill", "report"])
    p.add_argument("--variants", default="A,E,F,G")
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--concurrency", default="1,4")
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument(
        "--wiring", action="store_true", help="short wiring check instead of the full run"
    )
    p.add_argument("--run-id", default=None)
    p.add_argument("--reuse-offline", default=None, help="run dir whose offline rankings to reuse")
    p.add_argument("--run", help="report: run directory")
    p.add_argument("--out", default="docs/serving_benchmark.md")
    a = p.parse_args(argv)
    return {"run": cmd_run, "drill": cmd_drill, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
