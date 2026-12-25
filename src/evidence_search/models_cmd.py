"""Fetch and verify the two public base models at pinned revisions (explicit, never at startup).

The lock file `configs/models.lock.json` pins each repo to a commit and lists the sha256 of every
file, so a fetched copy is provably the one the experiments used."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

LOCK = Path("configs/models.lock.json")
MODELS_DIR = Path("models")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_lock(path: Path = LOCK) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["models"]


def verify_model(entry: dict, root: Path = MODELS_DIR) -> list[str]:
    """Problems with the local copy of one model (empty list = verified)."""
    d = root / entry["name"]
    if not d.is_dir():
        return [f"{entry['name']}: not downloaded ({d})"]
    problems = []
    rev = d / "REVISION"
    have = rev.read_text().strip() if rev.exists() else None
    if have != entry["revision"]:
        problems.append(f"{entry['name']}: REVISION {have!r} != pinned {entry['revision']!r}")
    for rel, want in entry["files"].items():
        f = d / rel
        if not f.is_file():
            problems.append(f"{entry['name']}: missing file {rel}")
        elif sha256(f) != want:
            problems.append(f"{entry['name']}: sha256 mismatch for {rel}")
    return problems


def make_lock(root: Path = MODELS_DIR, spec: list[dict] | None = None) -> list[dict]:
    """Build lock entries from verified-good local copies (used once to create the lock file)."""
    out = []
    for e in spec or load_lock():
        d = root / e["name"]
        files = {
            f.relative_to(d).as_posix(): sha256(f)
            for f in sorted(d.rglob("*"))
            if f.is_file() and f.name != "REVISION"
        }
        out.append({**{k: e[k] for k in ("name", "repo", "revision")}, "files": files})
    return out


def fetch_model(entry: dict, root: Path = MODELS_DIR) -> None:
    from huggingface_hub import snapshot_download

    tmp = root / (entry["name"] + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    snapshot_download(
        entry["repo"],
        revision=entry["revision"],
        local_dir=tmp,
        allow_patterns=list(entry["files"]),
    )
    shutil.rmtree(tmp / ".cache", ignore_errors=True)
    (tmp / "REVISION").write_text(entry["revision"], encoding="utf-8")
    dest = root / entry["name"]
    if dest.exists():
        raise FileExistsError(f"{dest} exists but did not verify; move it away, then retry")
    tmp.rename(dest)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cmd", choices=["fetch", "verify"])
    p.add_argument("--lock", default=str(LOCK))
    p.add_argument("--dir", default=str(MODELS_DIR))
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    root = Path(a.dir)
    bad = 0
    for e in load_lock(Path(a.lock)):
        problems = verify_model(e, root)
        if a.cmd == "fetch" and problems:
            if a.dry_run:
                print(f"would fetch {e['repo']} @ {e['revision'][:10]} -> {root / e['name']}")
                continue
            print(f"fetching {e['repo']} @ {e['revision'][:10]} ...", flush=True)
            root.mkdir(parents=True, exist_ok=True)
            fetch_model(e, root)
            problems = verify_model(e, root)
        print(f"{'OK  ' if not problems else 'FAIL'} {e['name']} @ {e['revision'][:10]}")
        for pr in problems:
            print("   ", pr)
        bad += bool(problems)
    return 1 if bad and not a.dry_run else 0


if __name__ == "__main__":
    sys.exit(main())
