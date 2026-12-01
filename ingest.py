"""Build the corpus: Europe PMC open-access papers plus SportRxiv preprints, then index.

    python ingest.py                     # full run with the seed queries in liftrag/config.py
    python ingest.py --max 100           # smaller first run (cap per source)
    python ingest.py --sources europepmc # one source only
    python ingest.py --reindex           # rebuild the vector store from saved papers only

Re-running is safe: papers already saved under data/papers are skipped. After this,
`python refresh.py` pulls only what is new.
"""
import argparse

from liftrag import config, corpus, index, refresh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=config.MAX_PAPERS, help="max new papers per source")
    ap.add_argument("--per-query", type=int, default=config.PER_QUERY)
    ap.add_argument("--sources", nargs="+", choices=refresh.SOURCES, default=list(refresh.SOURCES))
    ap.add_argument("--reindex", action="store_true", help="skip downloading; re-embed saved papers")
    args = ap.parse_args()

    if args.reindex:
        papers = corpus.load_all()
        n = index.index_papers(papers)
        print(f"\nIndexed {n} chunks from {len(papers)} papers into {config.CHROMA_DIR}")
        return
    refresh.run(args.sources, incremental=False, per_query=args.per_query, max_new=args.max)
    print(f"{len(corpus.load_all())} papers saved in total; index at {config.CHROMA_DIR}")


if __name__ == "__main__":
    main()
