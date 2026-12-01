"""Build the corpus: search Europe PMC, download open-access full text, parse, index.

    python ingest.py                 # full run with the seed queries in liftrag/config.py
    python ingest.py --max 100       # smaller first run
    python ingest.py --reindex       # rebuild the vector store from saved papers only

Re-running is safe: papers already saved under data/papers are skipped.
"""
import argparse
import time

from liftrag import config, corpus, index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=config.MAX_PAPERS)
    ap.add_argument("--per-query", type=int, default=config.PER_QUERY)
    ap.add_argument("--reindex", action="store_true", help="skip downloading; re-embed saved papers")
    args = ap.parse_args()

    if not args.reindex:
        seen: dict[str, dict] = {}
        for q in config.SEED_QUERIES:
            hits = corpus.search(q, args.per_query)
            new = 0
            for h in hits:
                if h["pmcid"] not in seen:
                    seen[h["pmcid"]] = h
                    new += 1
            print(f"{len(hits):>3} hits, {new:>3} new  | {q[:90]}")
            if len(seen) >= args.max:
                break
        records = list(seen.values())[: args.max]
        print(f"\n{len(records)} unique open-access papers. Downloading full text...")

        config.PAPERS_DIR.mkdir(parents=True, exist_ok=True)
        for i, rec in enumerate(records, 1):
            out = config.PAPERS_DIR / f"{rec['pmcid']}.json"
            if out.exists():
                continue
            paper = corpus.record_to_paper(rec)
            xml = corpus.fetch_fulltext(paper.pmcid)
            if xml:
                paper.sections = corpus.parse_jats(xml)
            corpus.save(paper)
            print(f"[{i}/{len(records)}] {paper.design:<34} {paper.short_cite:<28} {paper.title[:60]}")
            time.sleep(0.2)  # be polite to the API

    papers = corpus.load_all()
    n = index.index_papers(papers)
    print(f"\nIndexed {n} chunks from {len(papers)} papers into {config.CHROMA_DIR}")


if __name__ == "__main__":
    main()
