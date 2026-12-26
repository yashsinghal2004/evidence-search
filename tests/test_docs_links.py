"""Relative links in the product-facing docs must resolve (anchors and URLs are not fetched)."""

import re
from pathlib import Path

import pytest

DOCS = [Path("README.md"), *sorted(Path("docs").glob("*.md"))]
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")


def _targets(md: Path):
    text = re.sub(r"```.*?```", "", md.read_text(encoding="utf-8"), flags=re.S)
    for raw in LINK.findall(text):
        if raw.startswith(("http://", "https://", "mailto:", "#")):
            continue
        yield raw.split("#", 1)[0]


@pytest.mark.parametrize("md", DOCS, ids=str)
def test_relative_links_resolve(md):
    missing = [t for t in _targets(md) if t and not (md.parent / t).exists()]
    assert not missing, f"{md}: broken relative links {missing}"
