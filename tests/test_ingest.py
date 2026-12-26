"""Incremental ingestion: reuse, update with deletion, interrupt/resume, rollback, quarantine,
approval, encoder-change invalidation. HashEncoder is a SYNTHETIC test encoder (plumbing only)."""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path

import numpy as np
import pytest

from evidence_search import ingest
from evidence_search.ingest import ActiveIndex, HashEncoder

WORDS = (
    "alpha beta gamma delta epsilon zeta theta iota kappa lambda omicron sigma tau upsilon".split()
)


def corpus(n, tweak=None):
    rows = []
    for i in range(n):
        txt = f"{WORDS[i % 14]} {WORDS[(i * 3) % 14]} study number {i} reports finding {i * 7} in sample {i % 5}"
        rows.append({"id": f"d{i:04d}", "title": f"Title {i} {WORDS[i % 14]}", "text": txt})
    return rows


def write(path, rows, extra_lines=()):
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
        for line in extra_lines:
            fh.write(line + "\n")
    return path


def build(src, ns, enc=None, **kw):
    kw.setdefault("allow_unapproved", True)
    kw.setdefault("batch_size", 16)
    return ingest.build(src, ns, enc or HashEncoder(), **kw)


def search_ids(ns, query, enc=None, k=5):
    idx = ActiveIndex.open(ns)
    qv = (enc or HashEncoder()).encode([query])[0]
    return idx.version, [i for i, _ in idx.search_vec(qv, k)]


def test_first_build_publishes_validates_and_activates(tmp_path):
    src = write(tmp_path / "s.jsonl", corpus(50))
    ns = tmp_path / "ns"
    r = build(src, ns)
    assert r["published"] and r["activated"] and r["n_docs"] == 50
    assert r["stats"]["vectors_computed"] == 50 and r["stats"]["vectors_reused"] == 0
    assert r["stats"]["encode_batches"] == math.ceil(50 / 16)
    idx = ActiveIndex.open(ns)
    assert len(idx.ids) == 50 and idx.version == r["version"]
    assert idx.manifest["delta_vs_previous"]["added"] == 50
    # the vector of a document retrieves that document
    enc = HashEncoder()
    from evidence_search.ingest import doc_text

    d = corpus(50)[7]
    assert idx.search_vec(enc.encode([doc_text(d["title"], d["text"])])[0], 1)[0][0] == "d0007"


def test_identical_rerun_makes_zero_embedding_calls_and_no_new_version(tmp_path):
    src = write(tmp_path / "s.jsonl", corpus(40))
    ns = tmp_path / "ns"
    first = build(src, ns)
    enc = HashEncoder()
    again = build(src, ns, enc)
    assert enc.texts_encoded == 0 and again["stats"]["vectors_computed"] == 0
    assert again["stats"]["vectors_reused"] == 40
    assert again["published"] is False and again["version"] == first["version"]
    assert len(list((ns / "versions").iterdir())) == 1


def test_update_with_edit_add_and_delete_matches_clean_rebuild(tmp_path):
    rows = corpus(60)
    ns = tmp_path / "ns"
    build(write(tmp_path / "v1.jsonl", rows), ns)
    new = [dict(r) for r in rows if r["id"] not in ("d0003", "d0010")]  # two deletions
    new[0]["text"] = "completely rewritten abstract about zebrafish fins"  # edit
    new += [
        {"id": "n1", "title": "New", "text": "a brand new abstract"},
        {"id": "n2", "title": "New2", "text": "another new abstract"},
    ]
    enc = HashEncoder()
    r = build(write(tmp_path / "v2.jsonl", new), ns, enc)
    assert enc.texts_encoded == 3  # 1 edit + 2 additions, nothing else
    assert r["delta_vs_previous"] == {"added": 2, "edited": 1, "deleted": 2}
    clean_ns = tmp_path / "clean"
    build(tmp_path / "v2.jsonl", clean_ns)
    a, b = ActiveIndex.open(ns), ActiveIndex.open(clean_ns)
    assert a.ids == b.ids and np.array_equal(np.asarray(a.vecs), np.asarray(b.vecs))
    assert "d0003" not in a.ids and "d0010" not in a.ids and len(a.ids) == len(set(a.ids))
    _, hits = search_ids(ns, rows[3]["text"], k=60)
    assert "d0003" not in hits  # no stale hit for a deleted document


def test_interrupted_build_leaves_live_index_unchanged_then_resumes(tmp_path):
    rows = corpus(80)
    ns = tmp_path / "ns"
    build(write(tmp_path / "v1.jsonl", rows[:40]), ns)
    before = search_ids(ns, "alpha study", k=5)
    v2 = write(tmp_path / "v2.jsonl", rows)
    enc = HashEncoder()
    with pytest.raises(ingest.BuildInterrupted):
        build(v2, ns, enc, interrupt_after_batches=3)
    assert search_ids(ns, "alpha study", k=5) == before  # live results unchanged mid-failure
    assert enc.texts_encoded == 8  # rows 0-39 were reused; rows 40-47 were embedded and committed
    enc2 = HashEncoder()
    r = build(v2, ns, enc2)
    assert r["resumed"] is True and r["published"]
    assert enc2.texts_encoded == 32  # only the remaining new docs; committed work was not redone
    clean = tmp_path / "clean"
    build(v2, clean)
    assert ActiveIndex.open(ns).ids == ActiveIndex.open(clean).ids


def test_rollback_restores_previous_generation_and_refuses_a_corrupt_one(tmp_path):
    ns = tmp_path / "ns"
    r1 = build(write(tmp_path / "v1.jsonl", corpus(30)), ns)
    r2 = build(write(tmp_path / "v2.jsonl", corpus(45)), ns)
    assert ingest.read_active(ns)["version"] == r2["version"]
    pinned = ActiveIndex.open(ns)  # an in-flight answer pinned to v2
    ingest.rollback(ns)
    assert ingest.read_active(ns)["version"] == r1["version"]
    assert (
        len(ActiveIndex.open(ns).ids) == 30
        and len(pinned.ids) == 45
        and pinned.version == r2["version"]
    )
    del pinned  # release the memory map (Windows cannot rewrite a mapped file)
    gc.collect()
    # corrupt v2's vectors, then try to roll forward: refused, active untouched
    vpath = ns / "versions" / r2["version"] / "vectors.npy"
    vpath.write_bytes(vpath.read_bytes()[:-8] + b"\x00" * 8)
    with pytest.raises(ingest.IndexCorrupt):
        ingest.rollback(ns)
    assert ingest.read_active(ns)["version"] == r1["version"]


def test_encoder_change_invalidates_every_vector(tmp_path):
    src = write(tmp_path / "s.jsonl", corpus(30))
    ns = tmp_path / "ns"
    build(src, ns)
    other = HashEncoder(salt="v2")
    assert ingest.enc_key(other) != ingest.enc_key(HashEncoder())
    r = build(src, ns, other)
    assert other.texts_encoded == 30 and r["stats"]["vectors_reused"] == 0 and r["published"]


def test_malformed_and_conflicting_rows_are_quarantined_not_ingested(tmp_path):
    good = corpus(10)
    extra = [
        "{not json",
        json.dumps({"id": "", "title": "t", "text": "x"}),
        json.dumps({"id": "e1", "title": "t", "text": "   "}),
        json.dumps({"id": "e2", "title": 5, "text": "x"}),
        json.dumps({"id": "x" * 500, "title": "t", "text": "x"}),
        json.dumps(good[0]),  # identical duplicate: dropped silently
        json.dumps({**good[1], "text": "same id, different content"}),  # conflicting duplicate
    ]
    ns = tmp_path / "ns"
    r = build(write(tmp_path / "s.jsonl", good, extra), ns)
    assert (
        r["n_docs"] == 10
        and r["stats"]["quarantined"] == 6
        and r["stats"]["duplicate_identical"] == 1
    )
    assert (
        r["quarantine_reasons"]["conflicting_duplicate_id"] == 1
        and r["quarantine_reasons"]["malformed_json"] == 1
    )
    q = next((ns / "quarantine").glob("*.jsonl")).read_text()
    assert "same id, different content" not in q  # reasons and hashes only, not raw rows


def test_unapproved_or_changed_source_is_quarantined_and_live_index_kept(tmp_path):
    src = write(tmp_path / "s.jsonl", corpus(20))
    ns = tmp_path / "ns"
    approved = {"s": {"sha256": ingest.sha256_file(src)}}
    ok = ingest.build(src, ns, HashEncoder(), source_name="s", approved=approved, batch_size=8)
    assert ok["published"]
    write(
        tmp_path / "s.jsonl",
        corpus(20)[:19] + [{"id": "d0019", "title": "t", "text": "tampered after approval"}],
    )
    with pytest.raises(ingest.SourceNotApproved):
        ingest.build(src, ns, HashEncoder(), source_name="s", approved=approved)
    assert (
        ingest.read_active(ns)["version"] == ok["version"] and len(ActiveIndex.open(ns).ids) == 20
    )
    assert list((ns / "quarantined_sources").glob("*.json"))
    with pytest.raises(ingest.SourceNotApproved):  # no approved manifest at all
        ingest.build(src, ns, HashEncoder())


def test_failed_validation_publishes_nothing_and_keeps_active(tmp_path, monkeypatch):
    ns = tmp_path / "ns"
    r1 = build(write(tmp_path / "v1.jsonl", corpus(20)), ns)

    def boom(*a, **k):
        raise ingest.ValidationFailed("injected")

    monkeypatch.setattr(ingest, "_validate", boom)
    with pytest.raises(ingest.ValidationFailed):
        build(write(tmp_path / "v2.jsonl", corpus(30)), ns)
    assert ingest.read_active(ns)["version"] == r1["version"]
    assert len([p for p in (ns / "versions").iterdir() if not p.name.endswith(".tmp")]) == 1


def test_only_configured_sources_can_be_named_on_the_command_line():
    with pytest.raises(SystemExit):
        ingest.main(["build", "--source", "/etc/passwd", "--ns", "x", "--encoder", "hash"])
    cfg = json.loads(Path("configs/ingest_sources.json").read_text())
    assert "scifact" in cfg["sources"]


@pytest.mark.skipif(
    not Path("artifacts/data/scifact/corpus.jsonl").exists(),
    reason="BLOCKED: SciFact corpus absent",
)
def test_approved_manifest_matches_the_local_corpus():
    ap = json.loads(Path("configs/ingest_approved.json").read_text())
    assert ap["scifact"]["sha256"] == ingest.sha256_file(
        Path("artifacts/data/scifact/corpus.jsonl")
    )


def test_atomic_replace_survives_a_transient_permission_error(tmp_path, monkeypatch):
    """Reproduces the Windows failure seen in a long run: the rename briefly raised PermissionError."""
    real, calls = ingest.os.replace, {"n": 0}

    def flaky(a, b):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise PermissionError(5, "Access is denied")
        return real(a, b)

    monkeypatch.setattr(ingest.os, "replace", flaky)
    ingest._atomic_write(tmp_path / "x.json", '{"ok": true}')
    assert (tmp_path / "x.json").read_text() == '{"ok": true}' and calls["n"] == 3
    monkeypatch.setattr(
        ingest.os, "replace", lambda a, b: (_ for _ in ()).throw(PermissionError(5, "denied"))
    )
    with pytest.raises(PermissionError):  # a persistent failure is still reported
        ingest._atomic_write(tmp_path / "y.json", "{}")
