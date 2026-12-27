"""Provider timeout and readiness wiring (local stub only)."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient
from tests.test_answer import make_app
from tests.test_review_fixes import prov  # noqa: F401,F811

from evidence_search.rag import evalrun, generators


def test_timeout_and_max_tokens_come_from_the_environment_with_safe_fallbacks():
    env = {
        "EVIDENCE_GENERATOR_URL": "http://127.0.0.1:11434/v1/chat/completions",
        "EVIDENCE_GENERATOR_MODEL": "m",
        "EVIDENCE_GENERATOR_TIMEOUT_S": "90",
        "EVIDENCE_GENERATOR_MAX_TOKENS": "256",
    }
    g = generators.ProviderGenerator.from_env(env)
    assert g.timeout_s == 90.0 and g.max_tokens == 256
    for bad in ("abc", "-5", "0", ""):
        g = generators.ProviderGenerator.from_env({**env, "EVIDENCE_GENERATOR_TIMEOUT_S": bad})
        assert g.timeout_s == 20.0


def test_provider_timeout_is_clamped_below_the_answer_deadline(monkeypatch):
    g = generators.ProviderGenerator("http://127.0.0.1:9/v1", "m", timeout_s=120.0)
    app = make_app(monkeypatch, {"ANSWER_TIMEOUT_S": 30}, generator=g)
    cfg = TestClient(app).get("/v1/answer/config").json()
    assert cfg["limits"]["timeout_s"] == 30.0 and cfg["limits"]["provider_timeout_s"] == 29.0
    assert g.timeout_s == 29.0


def test_doctor_reports_first_and_second_call_and_no_credential(prov, monkeypatch, capsys):  # noqa: F811
    monkeypatch.setenv("EVIDENCE_GENERATOR_URL", f"http://127.0.0.1:{prov.server_port}/v1")
    monkeypatch.setenv("EVIDENCE_GENERATOR_MODEL", "m")
    monkeypatch.delenv("EVIDENCE_GENERATOR_KEY", raising=False)
    try:
        evalrun.cmd_doctor(None)
    except SystemExit:
        pass  # the stub returns no claims, so the canary fails; the report is what we check
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out["credential_sent"] is False and out["local"] is True
    assert "first_call_s" in out and "note" in out


def test_prompt_versions_are_pinned_to_files_and_selectable(monkeypatch):
    from pathlib import Path

    for name in ("answer-prompt-1", "answer-prompt-2"):
        saved = Path(f"prompts/{name}.txt").read_text(encoding="utf-8").strip()
        assert saved == generators.PROMPTS[name]
    assert generators.PROMPTS["answer-prompt-2"].startswith(generators.SYSTEM_PROMPT)
    env = {"EVIDENCE_GENERATOR_URL": "http://127.0.0.1:1/v1", "EVIDENCE_GENERATOR_MODEL": "m"}
    monkeypatch.setenv("EVIDENCE_GENERATOR_PROMPT", "answer-prompt-2")
    g = generators.ProviderGenerator.from_env(env)
    assert g.prompt_version == "answer-prompt-2"
    monkeypatch.setenv("EVIDENCE_GENERATOR_PROMPT", "nope")
    assert generators.ProviderGenerator.from_env(env) is None  # unknown prompt: generator off


def test_config_reports_the_prompt_the_provider_actually_uses(monkeypatch):
    monkeypatch.setenv("EVIDENCE_GENERATOR_PROMPT", "answer-prompt-2")
    g = generators.ProviderGenerator("http://127.0.0.1:9/v1", "m")
    cfg = TestClient(make_app(monkeypatch, {}, generator=g)).get("/v1/answer/config").json()
    assert cfg["prompt_version"] == "answer-prompt-2"
    cfg2 = TestClient(make_app(monkeypatch, {})).get("/v1/answer/config").json()
    assert cfg2["prompt_version"] == "answer-prompt-1"  # no provider: the default version
