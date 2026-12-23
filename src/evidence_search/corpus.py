"""Corpus / fixture loading with strict validation."""

from __future__ import annotations

import json
from pathlib import Path

from .types import Document


def load_corpus(path: str | Path) -> list[Document]:
    docs: list[Document] = []
    seen: set[str] = set()
    with open(path, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            doc_id = row.get("id")
            if not isinstance(doc_id, str) or not doc_id:
                raise ValueError(f"{path}:{line_no}: id must be a non-empty string")
            if doc_id in seen:
                raise ValueError(f"{path}:{line_no}: duplicate document id {doc_id!r}")
            seen.add(doc_id)
            docs.append(Document(id=doc_id, title=row.get("title", ""), text=row.get("text", "")))
    if not docs:
        raise ValueError(f"{path}: corpus is empty")
    return docs


def load_queries(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_qrels(path: str | Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            qid, did, rel = line.rstrip("\n").split("\t")
            qrels.setdefault(qid, {})[did] = int(rel)
    return qrels
