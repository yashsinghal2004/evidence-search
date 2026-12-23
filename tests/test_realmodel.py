"""Real-model checks: need artifacts/index/minilm-base and models/ (skipped otherwise)."""

import json
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.realmodel
INDEX = Path("artifacts/index/minilm-base")
pytestmark = [pytestmark, pytest.mark.skipif(not INDEX.exists(), reason="run `tasks.py index`")]

Q = "The amount of publicly available DNA data doubles every 10 months."


def test_cli_and_api_same_ids_for_every_mode(monkeypatch, capsys):
    from fastapi.testclient import TestClient

    from evidence_search.api import create_app
    from evidence_search.cli import main

    monkeypatch.setenv("EVIDENCE_CORPUS", "artifacts/data/scifact/corpus.jsonl")
    monkeypatch.setenv("EVIDENCE_INDEX", str(INDEX))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    client = TestClient(create_app())
    for mode in ("bm25", "dense", "hybrid"):
        assert (
            main(
                [
                    "search",
                    Q,
                    "--mode",
                    mode,
                    "--top-k",
                    "10",
                    "--json",
                    "--corpus",
                    os.environ["EVIDENCE_CORPUS"],
                    "--index-dir",
                    str(INDEX),
                ]
            )
            == 0
        )
        cli = [r["doc_id"] for r in json.loads(capsys.readouterr().out)["results"]]
        body = client.post("/v1/search", json={"query": Q, "mode": mode, "top_k": 10}).json()
        assert cli == [d["id"] for d in body["results"]] and len(cli) == 10
        assert body["pipeline"] == mode
