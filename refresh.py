"""Incremental refresh: pull papers published since the last run and index only those.

    python refresh.py                       # all sources
    python refresh.py --sources sportrxiv   # one source
    python refresh.py --since 2026-01-01    # override the saved date (all chosen sources)

Safe to run on a schedule (cron or launchd; see README). The last successful date per
source is kept in data/refresh_state.json, and each run re-checks a few days of overlap.
Exit code is 1 if any source failed, so a scheduler can alert on it.
"""
import argparse
import sys
from datetime import datetime

from liftrag import config, refresh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", choices=refresh.SOURCES, default=list(refresh.SOURCES))
    ap.add_argument("--since", help="YYYY-MM-DD; ignore the saved state and pull from this date")
    ap.add_argument("--per-query", type=int, default=config.REFRESH_PER_QUERY)
    args = ap.parse_args()

    if args.since:
        datetime.strptime(args.since, "%Y-%m-%d")  # validate

    print(f"Refresh started {datetime.now():%Y-%m-%d %H:%M}")
    counts = refresh.run(args.sources, incremental=True, per_query=args.per_query, since=args.since)
    print("Summary: " + ", ".join(f"{k}: {'FAILED' if v < 0 else f'{v} new'}" for k, v in counts.items()))
    sys.exit(1 if any(v < 0 for v in counts.values()) else 0)


if __name__ == "__main__":
    main()
