"""Command line: one input, one cited answer.

    python ask.py "is training to failure necessary for growth?"
    python ask.py --program my_program.txt
"""
import argparse
import sys

from liftrag import rag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?")
    ap.add_argument("--program", help="path to a training program text file ('-' for stdin)")
    args = ap.parse_args()
    if args.program:
        text = sys.stdin.read() if args.program == "-" else open(args.program).read()
        ans = rag.critique_program(text)
    elif args.question:
        ans = rag.answer_question(args.question)
    else:
        ap.error("give a question or --program")
    print(ans.markdown)
    print("\nSources")
    for s in ans.sources:
        if s.cited:
            m = s.meta
            print(f"[{s.n}] {rag.short_cite(m)}. {m['title']}. {m['journal']}. {m['design']}. {m['url']}")


if __name__ == "__main__":
    main()
