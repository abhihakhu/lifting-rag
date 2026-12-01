"""Command line: one input, one cited answer.

    python ask.py "is training to failure necessary for growth?"
    python ask.py --program my_program.txt
    python ask.py --program my_program.csv          # structured table (.csv/.tsv/.xlsx), see examples/
    python ask.py --disagree "does training to failure build more muscle?"
"""
import argparse
import sys

from liftrag import disagreement, program_input, rag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?")
    ap.add_argument("--program", help="path to a training program text file ('-' for stdin)")
    ap.add_argument("--disagree", action="store_true",
                    help="show conflicting studies side by side with sample sizes instead of one blended answer")
    args = ap.parse_args()
    if args.disagree:
        if not args.question:
            ap.error("--disagree needs a question")
        d = disagreement.analyze(args.question)
        print(d.to_markdown())
        _print_sources(d.sources)
        return
    if args.program and args.program.lower().endswith((".csv", ".tsv", ".xlsx", ".xls")):
        sp = program_input.load_file(args.program)
        for w in sp.warnings:
            print(f"note: {w}", file=sys.stderr)
        ans = rag.critique_program(sp)
    elif args.program:
        text = sys.stdin.read() if args.program == "-" else open(args.program).read()
        ans = rag.critique_program(text)
    elif args.question:
        ans = rag.answer_question(args.question)
    else:
        ap.error("give a question or --program")
    print(ans.markdown)
    _print_sources(ans.sources)


def _print_sources(sources):
    print("\nSources")
    for s in sources:
        if s.cited:
            m = s.meta
            print(f"[{s.n}] {rag.short_cite(m)}. {m['title']}. {m['journal']}. {m['design']}. {m['url']}")


if __name__ == "__main__":
    main()
