"""Build docs/report.md and plots from run artifacts only (nothing hand-typed). Rows with no
artifact are printed as 'not measured'."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import resolve, runs  # noqa: E402

DOCS = Path("docs")
NM = "not measured"


def jl(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def f(x, nd=4):
    return NM if x is None else f"{x:.{nd}f}"


def newest(name, where=lambda c: True):
    try:
        return runs.find_run(name, where)
    except FileNotFoundError:
        return None


def _med(rs):
    def med(key):
        vals = sorted(r[key] for r in rs if r[key] is not None)
        return vals[len(vals) // 2]

    return med


def train_status_line(name: str, run_dir: Path | None) -> str:
    """Completion state read from the run's own artifacts (status.json, summary.json, metrics)."""
    if not run_dir:
        return f"{name}: no run recorded."
    cfg, em = jl(run_dir / "config.json") or {}, jl(run_dir / "epoch_metrics.json") or []
    planned, done = cfg.get("epochs"), len(em)
    status = jl(run_dir / "status.json")
    if status:
        state = status["state"]
    elif (run_dir / "summary.json").exists():
        state = "completed"
    else:
        state = "incomplete (no summary.json or status.json: the process ended before finishing)"
    curve = jl(run_dir / "train_curve.json") or []
    last = f", last logged step {curve[-1]['step']}" if curve else ""
    return (
        f"{name}: {state}; {done} of {planned} epochs evaluated{last}. "
        + ("" if state == "completed" else "Results of the evaluated epochs are kept as they are. ")
    ).rstrip()


class SourceMismatch(ValueError):
    """The chosen run directories do not describe one consistent experiment."""


SOURCE_KEYS = {
    "eval_dev": "eval-dev",
    "train_D0": "train-D0",
    "train_D1": "train-D1",
    "rerank_E": "rerank-dev",
    "rerank_bm25": "rerank-dev",
    "loadtest": "loadtest-run",
    "include_G": "train-reranker-G",
    "bench": "benchmark-inference",
    "drill": "loadtest-drill",
    "final": "final-eval",
}


def select_sources(overrides: dict[str, str] | None = None, root: Path = Path("runs")) -> dict:
    """Run directories to report on. Order of precedence: explicit override, the run recorded in
    the frozen selection manifest, the run named in the final-eval lock file; only as a last
    resort the newest run of that kind (and the report says so). Never mixes silently."""
    overrides = overrides or {}
    man = jl(resolve.MANIFEST) or {}
    recorded = {k: resolve.portable(v) for k, v in man.get("sources", {}).items()}
    lock = Path("artifacts/final_eval.lock")
    if lock.exists():
        recorded.setdefault("final", root / lock.read_text().split()[0])
    out, how = {}, {}
    for key in SOURCE_KEYS:
        if key in overrides:
            out[key], how[key] = resolve.portable(overrides[key]), "explicit"
        elif key in recorded:
            out[key], how[key] = recorded[key], "frozen manifest / lock"
        else:
            where = {"rerank_E": lambda c: c["first_stage"] == "hybrid"}.get(key)
            if key == "rerank_bm25":
                where = lambda c: c["first_stage"] == "bm25"  # noqa: E731
            try:
                out[key] = runs.find_run(SOURCE_KEYS[key], where or (lambda c: True), root)
                how[key] = "NEWEST of its kind (not pinned)"
            except FileNotFoundError:
                out[key], how[key] = None, "absent"
    out["_how"] = how
    return out


def validate_sources(src: dict) -> list[str]:
    """Consistency problems between the selected runs (empty list = compatible)."""
    bad = []

    def cfg(k):
        d = src.get(k)
        return jl(Path(d) / "config.json") if d else None

    for k in ("eval_dev", "rerank_E", "rerank_bm25"):
        c = cfg(k)
        if c and c.get("split") != "validation":
            bad.append(f"{k}: split is {c.get('split')!r}, expected 'validation'")
    ce, cb = cfg("rerank_E"), cfg("rerank_bm25")
    if ce and ce.get("first_stage") != "hybrid":
        bad.append("rerank_E: first stage is not hybrid")
    if cb and cb.get("first_stage") != "bm25":
        bad.append("rerank_bm25: first stage is not bm25")
    if ce and cb and ce.get("cross_encoder_revision") != cb.get("cross_encoder_revision"):
        bad.append("rerank runs used different cross-encoder revisions")
    d1 = src.get("train_D1")
    if ce and d1 and (Path(d1) / "epoch_metrics.json").exists():
        want = f"D1-seed42-e{resolve.best_epoch_from_run(d1)}"
        if not resolve.posix(ce.get("index", "")).endswith(want):
            bad.append(f"rerank_E index {ce.get('index')!r} is not the selected D1 index {want}")
    g = cfg("include_G")
    if (
        g
        and ce
        and not resolve.posix(g.get("first_stage_file", "")).startswith(
            resolve.posix(src["rerank_E"])
        )
    ):
        bad.append("G was evaluated on a different first-stage run than rerank_E")
    return bad


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build docs/report.md from explicit run IDs")
    for k in SOURCE_KEYS:
        ap.add_argument(f"--{k.replace('_', '-')}", default=None, help="run dir (default: pinned)")
    ap.add_argument("--out", default=str(DOCS / "report.md"))
    ap.add_argument("--check", action="store_true", help="validate sources and exit")
    a = ap.parse_args(argv)
    src = select_sources({k: getattr(a, k) for k in SOURCE_KEYS if getattr(a, k)})
    problems = validate_sources(src)
    for k, v in src.items():
        if k != "_how":
            print(f"{k:12} {v}  [{src['_how'][k]}]")
    if problems:
        print("SOURCE MISMATCH:\n  " + "\n  ".join(problems))
        return 2
    if a.check:
        print("sources compatible")
        return 0
    return build(src, Path(a.out))


def build(src: dict, out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    L: list[str] = [
        "# Experiment report",
        "",
        "Generated by `python tasks.py report` from files under `runs/`. "
        "**Validation** = 121 held-out *training* queries used for all selection. "
        "**Test** = the official 300 queries, evaluated once after freezing.",
        "",
        "> Dated clarifications (2026-12-24), including that G's latency was not measured "
        "in this report: see [clarifications.md](clarifications.md). "
        "New validation-only serving numbers: "
        "[serving_benchmark.md](serving_benchmark.md).",
        "",
    ]
    ev = src["eval_dev"]
    dev = jl(ev / "metrics.json") if ev else None
    d0d, d1d = src["train_D0"], src["train_D1"]
    rE, rB = src["rerank_E"], src["rerank_bm25"]
    bench, lt, drill = src["bench"], src["loadtest"], src["drill"]
    gdir, fin = src["include_G"], src["final"]
    man = jl(resolve.MANIFEST)

    # ---- validation table ----
    rows = []  # (label, ndcg, r10, mrr, r100, source)
    if dev:
        for k, lab in (
            ("bm25", "A BM25"),
            ("dense", "B dense (pretrained)"),
            ("hybrid", "C hybrid RRF (A+B)"),
        ):
            m = dev[k]
            rows.append((lab, m["nDCG@10"], m["Recall@10"], m["MRR@10"], m["Recall@100"], ev.name))
    for lab, d in (("D0 dense (positives + in-batch)", d0d), ("D1 dense (+ hard negatives)", d1d)):
        em = jl(d / "epoch_metrics.json") if d else None
        if em:
            b = max(em, key=lambda m: m["dense"]["nDCG@10"])
            x = b["dense"]
            rows.append(
                (
                    f"{lab}, epoch {b['epoch']}",
                    x["nDCG@10"],
                    x["Recall@10"],
                    x["MRR@10"],
                    x["Recall@100"],
                    d.name,
                )
            )
    em1 = jl(d1d / "epoch_metrics.json") if d1d else None
    if em1:
        b = max(em1, key=lambda m: m["dense"]["nDCG@10"])["E_hybrid"]
        rows.append(
            (
                "E hybrid (A + D1 epoch 1)",
                b["nDCG@10"],
                b["Recall@10"],
                b["MRR@10"],
                b["Recall@100"],
                d1d.name,
            )
        )
    for lab, d in (("F rerank@20 on E", rE), ("F rerank@20 on BM25 (extra)", rB)):
        m = jl(d / "metrics.json") if d else None
        if m:
            x = m["rerank@20"]
            rows.append((lab, x["nDCG@10"], x["Recall@10"], x["MRR@10"], None, d.name))
    gm = jl(gdir / "metrics.json") if gdir else None
    rows.append(
        ("G fine-tuned reranker @20 on E",)
        + (
            (gm["G"]["nDCG@10"], gm["G"]["Recall@10"], gm["G"]["MRR@10"], None, gdir.name)
            if gm
            else (None, None, None, None, "pending / not run")
        )
    )
    L += [
        "## Validation results (121 queries; selection data, not a final claim)",
        "",
        "| system | nDCG@10 | Recall@10 | MRR@10 | Recall@100 | run |",
        "|---|---|---|---|---|---|",
    ]
    L += [f"| {r[0]} | {f(r[1])} | {f(r[2])} | {f(r[3])} | {f(r[4])} | `{r[5]}` |" for r in rows]
    L += [
        "",
        "Recall@100 is shown for first-stage retrievers only (rerankers reorder a fixed list).",
        "",
    ]

    # ---- training ----
    L += [
        "## Training (validation nDCG@10 by epoch)",
        "",
        "| run | epoch | dense | E hybrid | dense R@100 |",
        "|---|---|---|---|---|",
    ]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for name, d in (("D0", d0d), ("D1", d1d)):
        em = jl(d / "epoch_metrics.json") if d else None
        for m in em or []:
            L.append(
                f"| {name} | {m['epoch']} | {m['dense']['nDCG@10']:.4f} | "
                f"{m['E_hybrid']['nDCG@10']:.4f} | {m['dense']['Recall@100']:.4f} |"
            )
        curve = jl(d / "train_curve.json") if d else None
        if curve:
            xs = [c["step"] for c in curve]
            ys = [c["loss"] for c in curve]
            k = 10
            sm = [
                sum(ys[max(0, i - k) : i + 1]) / len(ys[max(0, i - k) : i + 1])
                for i in range(len(ys))
            ]
            ax.plot(xs, sm, label=f"{name} (10-step mean)")
    ax.set(xlabel="step", ylabel="training loss", title="Training curves")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path.parent / "training_curves.png", dpi=130)
    plt.close(fig)
    L += [
        "",
        "![training curves](training_curves.png)",
        "",
        *[train_status_line(n, d) for n, d in (("D0", d0d), ("D1", d1d))],
        "Single seed (42); no variance estimate.",
        "",
    ]

    # ---- reranking ----
    L += [
        "## Reranking depth (cross-encoder, validation)",
        "",
        "| first stage | depth | nDCG@10 | candidate recall@depth | CE latency p50 ms | p95 ms |",
        "|---|---|---|---|---|---|",
    ]
    for lab, d in (("E hybrid", rE), ("BM25", rB)):
        m = jl(d / "metrics.json") if d else None
        for k, v in (m or {}).items():
            if k.startswith("rerank@"):
                L.append(
                    f"| {lab} | {k.split('@')[1]} | {v['nDCG@10']:.4f} | "
                    f"{v['candidate_recall_at_depth']:.4f} | {v['ce_latency_ms_p50']:.0f} | "
                    f"{v['ce_latency_ms_p95']:.0f} |"
                )
    L += [
        "",
        "A reranker only reorders what the first stage returned, so candidate recall at the "
        "chosen depth caps what it can achieve.",
        "",
    ]

    # ---- ONNX ----
    L += ["## Inference optimisation (same pairs, same CPU, depth 20, 121 queries)", ""]
    bm = jl(bench / "benchmark.json") if bench else None
    if bm:
        L += [
            "| backend | model MB | p50 ms | p95 ms | pairs/s | peak RSS MB | max |logit diff| "
            "| top-10 overlap | nDCG@10 |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for b, r in bm.items():
            if b.startswith("_") or "error" in r:
                continue
            L.append(
                f"| {b} | {r['model_bytes'] / 2**20:.1f} | {r['latency_ms_p50']:.0f} | "
                f"{r['latency_ms_p95']:.0f} | {r['pairs_per_s']:.1f} | {r['peak_rss_mb']:.0f} | "
                f"{r['max_abs_diff_vs_torch']:.2g} | {r['top10_overlap_vs_torch']:.3f} | "
                f"{r['ndcg10']:.4f} |"
            )
        L += ["", "GPU FP16 vs FP32: " + NM + " (CPU-only torch build on this machine).", ""]
    else:
        L += [NM, ""]

    # ---- load test ----
    L += [
        "## End-to-end HTTP load test (validation queries, top_k=10, load generator on same host)",
        "",
    ]
    s = jl(lt / "summary.json") if lt else None
    xs_, ys_ = [], []
    if s:
        L += [
            "| config | conc. | runs | ok req (sum) | p50 ms | p95 ms (median of runs) | ok rps | "
            "fallbacks | non-2xx | small sample? |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for name, v in s.items():
            for c in sorted({k.split("_")[0] for k in v["runs"]}):
                rs = [r for k, r in v["runs"].items() if k.startswith(c + "_")]
                med = _med(rs)
                L.append(
                    f"| {name} | {c[1:]} | {len(rs)} | {sum(r['n_ok_no_fallback'] for r in rs)} | "
                    f"{med('p50_ms'):.0f} | {med('p95_ms'):.0f} | "
                    f"{sum(r['rps_ok'] for r in rs) / len(rs):.2f} | "
                    f"{sum(r['fallbacks'] for r in rs)} | {sum(r['non_2xx'] for r in rs)} | "
                    f"{'YES' if any(r['small_sample_warning'] for r in rs) else 'no'} |"
                )
                if c == "c1":
                    xs_.append(med("p95_ms"))
                    ys_.append(name)
            L.append(
                f"| {name} | | | cold start {v['cold_start_s']:.0f} s; peak RSS "
                f"{v['peak_rss_mb']:.0f} MB | | | | | | |"
            )
        L += [
            "",
            "End-to-end P95 is measured per request, never summed from stage P95s. Monetary "
            "cost per 1,000 requests: not reported (no defensible hourly price; local machine).",
            "",
        ]
    else:
        L += [NM, ""]
    dr = jl(drill / "drill.json") if drill else None
    if dr:
        L += [
            "### Failure drill (reranker down, then recovered)",
            "",
            "```json",
            json.dumps({k: v for k, v in dr.items() if k != "metrics_fallbacks"}, indent=1),
            "```",
            "",
        ]

    # ---- quality vs latency (validation) ----
    if man and s:
        fig, ax = plt.subplots(figsize=(6, 3.8))
        for c in man["candidates"]:
            ax.scatter(c["p95_ms_c1_median_of_runs"], c["val_ndcg10"], s=60)
            ax.annotate(
                c["system"],
                (c["p95_ms_c1_median_of_runs"], c["val_ndcg10"]),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize=8,
            )
        ax.axvline(500, ls="--", c="gray")
        ax.set(
            xlabel="end-to-end P95 latency, concurrency 1 (ms, HTTP)",
            ylabel="validation nDCG@10",
            title="Quality vs latency (VALIDATION queries)",
        )
        ax.set_xscale("log")
        fig.tight_layout()
        fig.savefig(out_path.parent / "quality_vs_latency.png", dpi=130)
        plt.close(fig)
        L += [
            "![quality vs latency](quality_vs_latency.png)",
            "",
            "Dashed line = 500 ms P95 budget.",
            "",
        ]

    # ---- decision ----
    L += ["## Frozen decision", ""]
    if man:
        L += [
            f"Selected: **{man['selected']}** (`auto` mode = `{man['auto_mode']}`). "
            f"{man['rationale']}.",
            "",
            "| candidate | val nDCG@10 | P95 ms (c=1) | fail/fallback | eligible |",
            "|---|---|---|---|---|",
        ]
        for c in man["candidates"]:
            L.append(
                f"| {c['system']} | {c['val_ndcg10']:.4f} | {c['p95_ms_c1_median_of_runs']:.0f} | "
                f"{c['fail_or_fallback_rate']:.3f} | {c['eligible']} |"
            )
        L.append("")
    else:
        L += [NM + " (run `tasks.py freeze`).", ""]

    # ---- final ----
    L += ["## Final held-out TEST results (300 queries, evaluated once after freezing)", ""]
    fm = jl(fin / "metrics.json") if fin else None
    if fm:
        L += [
            "| variant | nDCG@10 | Recall@10 | MRR@10 | Recall@100 | Δ nDCG@10 vs BM25 [95% CI] |",
            "|---|---|---|---|---|---|",
        ]
        for v, m in fm.items():
            ci = (
                "—"
                if v == "A_bm25"
                else (
                    f"{m['paired_ndcg10_diff_vs_bm25']:+.4f} "
                    f"[{m['ci95_low']:+.4f}, {m['ci95_high']:+.4f}]"
                )
            )
            L.append(
                f"| {v} | {m['nDCG@10']:.4f} | {m['Recall@10']:.4f} | {m['MRR@10']:.4f} | "
                f"{m['Recall@100']:.4f} | {ci} |"
            )
        L += [
            "",
            f"Run `{fin.name}`. CI: seeded paired query bootstrap, 10,000 resamples. Related "
            "claims share papers and judgments are incomplete, so intervals are optimistic.",
            "",
        ]
    else:
        L += [NM + " (run `tasks.py eval-final`).", ""]
    L += [
        "## Measurement conditions (power state recorded per run)",
        "",
        "| run | power at start |",
        "|---|---|",
    ]
    for d in (ev, rE, rB, bench, lt, drill, fin):
        if d is None:
            continue
        env = jl(d / "environment.json") or {}
        pw = env.get("power")
        if pw:
            state = ("on battery" if pw.get("on_battery") else "plugged in") + (
                f" ({pw['battery_percent']}%)"
            )
        else:
            state = "not recorded (field added later; machine was seen on battery then)"
        L.append(f"| `{d.name}` | {state} |")
    L += [
        "",
        "Latency from runs with an unrecorded or battery power state is indicative only; the "
        "HTTP load test and failure drill were run plugged in.",
        "",
    ]
    out_path.write_text("\n".join(L), encoding="utf-8")
    print("wrote", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
