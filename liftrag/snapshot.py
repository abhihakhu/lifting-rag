"""Portable corpus snapshot, used to ship the papers to a host that can't run ingestion.

The Chroma folder is a binary store tied to the chromadb version, so it is not committed.
Instead the parsed papers go into one gzipped JSON-lines file that is small enough for git,
and the deployed app re-embeds them on first start.

    python -m liftrag.snapshot export      # data/papers/*.json -> snapshot/papers.jsonl.gz
    python -m liftrag.snapshot build       # snapshot -> data/chroma (what the app does on boot)
"""
from __future__ import annotations

import argparse
import gzip
import json
from dataclasses import asdict
from pathlib import Path

from . import config
from .corpus import Paper, load_all

SNAPSHOT = config.ROOT / "snapshot" / "papers.jsonl.gz"


def export(papers: list[Paper], path: Path = SNAPSHOT) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    # mtime=0 keeps the file byte-identical when the papers haven't changed (clean git diffs).
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        for p in sorted(papers, key=lambda p: p.pmcid):
            gz.write((json.dumps(asdict(p), ensure_ascii=False) + "\n").encode())
    return len(papers)


def load(path: Path = SNAPSHOT) -> list[Paper]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [Paper(**json.loads(line)) for line in f if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["export", "build"])
    ap.add_argument("--path", type=Path, default=SNAPSHOT)
    args = ap.parse_args()
    if args.action == "export":
        n = export(load_all(), args.path)
        size = args.path.stat().st_size / 1e6
        print(f"Wrote {n} papers to {args.path} ({size:.1f} MB). Commit it to deploy.")
    else:
        from .index import index_papers
        papers = load(args.path)
        print(f"Indexed {index_papers(papers)} chunks from {len(papers)} papers into {config.CHROMA_DIR}")


if __name__ == "__main__":
    main()
