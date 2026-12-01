"""Pull papers from every source and index only the new ones.

Used by `ingest.py` (first build: no date limit) and `refresh.py` (incremental: only
papers that appeared since the last successful run, minus a few days of overlap).
"""
from __future__ import annotations

import json
import time
from datetime import date, timedelta

from . import config, corpus, index, sportrxiv

SOURCES = ("europepmc", "sportrxiv")


# --- State -------------------------------------------------------------------
def load_state() -> dict:
    try:
        return json.loads(config.REFRESH_STATE.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_state(state: dict) -> None:
    config.REFRESH_STATE.parent.mkdir(parents=True, exist_ok=True)
    config.REFRESH_STATE.write_text(json.dumps(state, indent=1, sort_keys=True))


def since_for(source: str, state: dict, overlap_days: int = config.REFRESH_OVERLAP_DAYS) -> str | None:
    last = state.get(source)
    if not last:
        return None
    return (date.fromisoformat(last) - timedelta(days=overlap_days)).isoformat()


def _have(paper_id: str) -> bool:
    return corpus.paper_path(paper_id).exists()


# --- Europe PMC --------------------------------------------------------------
def pull_europepmc(since: str | None, per_query: int, max_new: int, log=print) -> list[corpus.Paper]:
    seen: dict[str, dict] = {}
    for q in config.SEED_QUERIES:
        hits = corpus.search(q, per_query, since=since)
        new = 0
        for h in hits:
            if h["pmcid"] not in seen and not _have(h["pmcid"]):
                seen[h["pmcid"]] = h
                new += 1
        log(f"{len(hits):>3} hits, {new:>3} new  | {q[:90]}")
        if len(seen) >= max_new:
            break
    records = list(seen.values())[:max_new]
    log(f"Europe PMC: {len(records)} new open-access papers. Downloading full text...")
    papers = []
    for i, rec in enumerate(records, 1):
        paper = corpus.record_to_paper(rec)
        xml = corpus.fetch_fulltext(paper.pmcid)
        if xml:
            paper.sections = corpus.parse_jats(xml)
        corpus.save(paper)
        papers.append(paper)
        log(f"[{i}/{len(records)}] {paper.design:<34} {paper.short_cite:<28} {paper.title[:60]}")
        time.sleep(0.2)  # be polite to the API
    return papers


# --- SportRxiv ---------------------------------------------------------------
def pull_sportrxiv(since: str | None, max_new: int, log=print) -> list[corpus.Paper]:
    records = sportrxiv.list_records(since)
    relevant = [r for r in records if sportrxiv.is_relevant(r) and not _have(r.paper_id)]
    log(f"SportRxiv: {len(records)} preprints listed, {len(relevant)} new and about resistance training.")
    papers = []
    for i, r in enumerate(relevant[:max_new], 1):
        paper = sportrxiv.fetch_paper(r)
        corpus.save(paper)
        papers.append(paper)
        body = "full text" if paper.sections else "abstract only"
        log(f"[{i}/{min(len(relevant), max_new)}] {paper.design:<34} {paper.short_cite:<28} "
            f"({body}) {paper.title[:50]}")
        time.sleep(0.2)
    return papers


# --- Both --------------------------------------------------------------------
def run(sources=SOURCES, incremental: bool = True, per_query: int = config.REFRESH_PER_QUERY,
        max_new: int = 10_000, since: str | None = None, collection=None, log=print) -> dict[str, int]:
    """Pull each source, index the new papers, and record today's date per source that
    succeeded. A failing source is reported and skipped so the others still refresh.
    `since` (YYYY-MM-DD) overrides the saved date for every source."""
    state = load_state()
    today = date.today().isoformat()
    counts: dict[str, int] = {}
    new: list[corpus.Paper] = []
    for src in sources:
        src_since = (since or since_for(src, state)) if incremental else None
        log(f"\n== {src} ({'since ' + src_since if src_since else 'no date limit'}) ==")
        try:
            if src == "europepmc":
                got = pull_europepmc(src_since, per_query, max_new, log)
            elif src == "sportrxiv":
                got = pull_sportrxiv(src_since, max_new, log)
            else:
                raise ValueError(f"unknown source {src!r}")
        except Exception as e:  # noqa: BLE001 - one source down shouldn't block the other
            log(f"!! {src} failed: {e}")
            counts[src] = -1
            continue
        new.extend(got)
        counts[src] = len(got)
        state[src] = today
    if new:
        n = index.index_papers(new, collection)
        log(f"\nIndexed {n} chunks from {len(new)} new papers.")
    else:
        log("\nNo new papers.")
    save_state(state)
    return counts
