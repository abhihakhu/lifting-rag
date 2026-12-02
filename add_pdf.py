"""Add your own papers (PDFs) to the index.

    python add_pdf.py paper1.pdf paper2.pdf
    python add_pdf.py paper.pdf --title "..." --authors "Smith J, Lee K" --year 2024 --doi 10.1234/abc

Title, authors and year are guessed from the PDF when not given. Study design is
auto-classified like any other paper. Scanned (image-only) PDFs have no text and are skipped.
"""
import argparse
from pathlib import Path

from liftrag import pdfs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--title", default="")
    ap.add_argument("--authors", default="")
    ap.add_argument("--year", type=int)
    ap.add_argument("--journal", default="")
    ap.add_argument("--doi", default="")
    args = ap.parse_args()
    if len(args.files) > 1 and (args.title or args.doi):
        ap.error("--title/--doi apply to one file; add files one at a time to set them")

    for f in args.files:
        try:
            p = pdfs.add_pdf(f.read_bytes(), filename=f.name, title=args.title, authors=args.authors,
                             year=args.year, journal=args.journal, doi=args.doi)
        except Exception as e:  # noqa: BLE001
            print(f"skipped {f.name}: {e}")
            continue
        print(f"added {p.pmcid}: {p.design} | {p.short_cite} | {p.title[:70]} "
              f"({len(p.sections)} sections)")


if __name__ == "__main__":
    main()
