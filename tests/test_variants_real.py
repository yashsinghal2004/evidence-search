"""Real-weights integration tests (A, B, D1, E, F, G). Skipped visibly when artifacts are absent:
the skip reason names every missing path, so a green run never hides blocked work."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")
CONFIG = Path("configs/variants.scifact.json")
REQUIRED = [
    "artifacts/data/scifact/corpus.jsonl",
    "artifacts/serving/selection_manifest.json",
    "artifacts/index/minilm-base/manifest.json",
    "artifacts/index/D1-seed42-e1/manifest.json",
    "artifacts/models/D1-seed42/epoch1/model.safetensors",
    "artifacts/models/reranker-G/model.safetensors",
    "models/all-MiniLM-L6-v2/model.safetensors",
    "models/ms-marco-MiniLM-L6-v2/model.safetensors",
]
MISSING = [p for p in REQUIRED if not Path(p).exists()]
# The manual real-model CI job sets REQUIRE_REAL_ARTIFACTS=1: missing artifacts then FAIL, not skip.
REQUIRE = os.environ.get("REQUIRE_REAL_ARTIFACTS") == "1"
pytestmark = [
    pytest.mark.realmodel,
    pytest.mark.skipif(
        bool(MISSING) and not REQUIRE, reason=f"BLOCKED: real artifacts missing: {MISSING}"
    ),
]


def test_required_artifacts_are_present():
    assert not MISSING, f"real artifacts missing: {MISSING}"


@pytest.fixture(scope="module")
def registry():
    from evidence_search.loader import load_registry

    return load_registry(config_path=CONFIG)


@pytest.fixture(scope="module")
def queries():
    from evidence_search.pipeline import dev_data

    return dev_data()[0][:6]  # validation queries only


def offline_ids(registry, name, text, k=10):
    v = registry.get(name)
    return [r["id"] for r in v.searcher.rank(text, v.mode, k)[0]]


def test_all_variants_load_with_pinned_fingerprints(registry):
    assert registry.names() == ["A", "B", "D1", "E", "F", "G"]
    assert all(v.available for v in registry.variants.values())
    f, g = registry.get("F").fingerprint, registry.get("G").fingerprint
    assert f["reranker"] != g["reranker"] and f["encoder"] == g["encoder"]


def test_g_loads_the_intended_weights_not_the_pretrained_reranker(registry):
    from safetensors.torch import load_file

    def check(name, path):
        ce = registry.get(name).searcher.reranker
        on_disk = load_file(str(Path(path) / "model.safetensors"))
        live = ce.model.state_dict()
        shared = [k for k in on_disk if k in live and on_disk[k].shape == live[k].shape]
        assert shared
        return all(bool((on_disk[k] == live[k]).all()) for k in shared)

    assert check("G", "artifacts/models/reranker-G")
    assert check("F", "models/ms-marco-MiniLM-L6-v2")
    g = registry.get("G").searcher.reranker.model.state_dict()
    f = registry.get("F").searcher.reranker.model.state_dict()
    assert any(not bool((g[k] == f[k]).all()) for k in g if k in f)  # G genuinely differs from F


def test_f_and_g_rerank_the_same_top20_candidates_of_e(registry, queries):
    for q in queries[:3]:
        e = offline_ids(registry, "E", q["text"], 100)
        for name in ("F", "G"):
            out = offline_ids(registry, name, q["text"], 100)
            assert set(out[:20]) == set(e[:20]) and out[20:] == e[20:]
    # they are different models: at least one query is ordered differently
    assert any(
        offline_ids(registry, "F", q["text"], 20) != offline_ids(registry, "G", q["text"], 20)
        for q in queries
    )


def test_api_returns_offline_ids_and_reports_the_variant(registry, queries, monkeypatch):
    from fastapi.testclient import TestClient

    from evidence_search.api import create_app

    monkeypatch.setenv("TIMEOUT_S", "30")
    client = TestClient(create_app(registry=registry))
    for name in ("A", "B", "D1", "E", "F", "G"):
        n = 3 if name in ("F", "G") else len(queries)
        for q in queries[:n]:
            r = client.post("/v1/search", json={"query": q["text"], "variant": name, "top_k": 10})
            b = r.json()
            assert r.status_code == 200 and b["actual_variant"] == name
            assert b["requested_variant"] == name and b["fallback_reason"] is None
            assert [x["id"] for x in b["results"]] == offline_ids(registry, name, q["text"], 10)
    meta = client.get("/v1/variants").json()
    assert [v["name"] for v in meta["variants"]] == ["A", "B", "D1", "E", "F", "G"]
    assert not any("path" in json.dumps(v).lower() for v in meta["variants"])  # no filesystem paths


def test_cli_matches_offline_for_each_family(registry, queries, capsys):
    from evidence_search.cli import main

    q = queries[0]["text"]
    for name in ("A", "E", "G"):
        rc = main(
            ["search", q, "--variant", name, "--config", str(CONFIG), "--top-k", "10", "--json"]
        )
        assert rc == 0
        out = json.loads(capsys.readouterr().out)
        assert [r["doc_id"] for r in out["results"]] == offline_ids(registry, name, q, 10)


def test_g_reproduces_the_historical_g_run_rankings(registry):
    """Provenance: the checkpoint at artifacts/models/reranker-G orders validation candidates
    exactly as the saved G training run did (same candidates, same top 10)."""
    from evidence_search.pipeline import dev_data
    from evidence_search.resolve import portable

    run = Path("runs/20261223-104714-train-reranker-G-de7e08b02e19")
    if not (run / "rankings.json").exists():
        pytest.skip("historical G run rankings not present")
    hist = json.loads((run / "rankings.json").read_text())
    first = json.loads(
        portable(json.loads((run / "config.json").read_text())["first_stage_file"]).read_text()
    )
    for q in dev_data()[0][:8]:
        assert offline_ids(registry, "E", q["text"], 100) == first[q["id"]]
        assert offline_ids(registry, "G", q["text"], 10) == hist[q["id"]][:10]


def test_stale_pin_refuses_to_load(tmp_path):
    from evidence_search.loader import load_registry
    from evidence_search.variants import StaleArtifactError

    cfg = json.loads(CONFIG.read_text())
    cfg["encoders"]["D1"]["expect"]["weights"] = "0" * 64
    bad = tmp_path / "cfg.json"
    bad.write_text(json.dumps(cfg))
    with pytest.raises(StaleArtifactError, match="weights sha256"):
        load_registry(config_path=bad, only=["E"])


def test_scores_are_float32_finite(registry, queries):
    v = registry.get("G")
    docs = [v.searcher.docs[i] for i in offline_ids(registry, "E", queries[0]["text"], 5)]
    s = v.searcher.reranker.score(queries[0]["text"], docs)
    assert s.dtype == np.float32 and np.isfinite(s).all()


def _serve_known_query(cfg_path):
    """Build the app exactly as a server start would, then ask a known validation query."""
    import asyncio

    import httpx

    from evidence_search.api import create_app
    from evidence_search.loader import load_registry

    app = create_app(registry=load_registry(config_path=cfg_path, only=["A", "E"]))

    async def go():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://t"
        ) as c:
            ready = await c.get("/health/ready")
            body = (
                await c.post("/v1/search", json={"query": QUERY_211, "variant": "E", "top_k": 10})
            ).json()
            return ready.status_code, [r["id"] for r in body["results"]]

    return asyncio.run(go())


QUERY_211 = "COPI coatmer is involved in viral replication."


def test_rollback_rejects_mismatched_bundle_before_traffic_then_recovers(tmp_path):
    """New bundle = wrong weights pin or an index built by other weights. Neither may start serving;
    the previous (compatible) config then serves the known query with clean readiness."""
    from evidence_search.loader import load_registry
    from evidence_search.variants import StaleArtifactError

    good = json.loads(CONFIG.read_text())
    wrong_pin = json.loads(CONFIG.read_text())
    wrong_pin["rerankers"]["G"]["expect"]["weights"] = "0" * 64
    wrong_index = json.loads(CONFIG.read_text())
    d1 = wrong_index["encoders"]["D1"]
    d1.pop("retriever")
    d1.update(model="artifacts/models/D1-seed42/epoch1", index="artifacts/index/minilm-base")
    for name, cfg in (("pin", wrong_pin), ("index", wrong_index)):
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps(cfg))
        with pytest.raises(Exception) as e:  # noqa: PT011
            load_registry(config_path=p, only=["A", "E", "G"])
        assert isinstance(e.value, StaleArtifactError | RuntimeError | ValueError), name
    prev = tmp_path / "previous.json"
    prev.write_text(json.dumps(good))
    status, ids = _serve_known_query(prev)
    assert status == 200
    first = json.loads(
        Path("runs/20261223-101300-rerank-dev-6dce87e291ff/first_stage.json").read_text()
    )
    qid = next(
        q["id"]
        for q in __import__("evidence_search.pipeline").pipeline.dev_data()[0]
        if q["text"] == QUERY_211
    )
    assert ids == first[qid][:10]
