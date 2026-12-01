"""Run the eval set through the evidence answerer and score the answers.

    python -m evals.run                         # all questions, answers + judge
    python -m evals.run --ids failure-hypertrophy,rep-tempo
    python -m evals.run --limit 5 --no-judge    # cheap smoke test: rating + citation coverage only
    python -m evals.run --answers evals/results/<run>/answers.jsonl   # re-score saved answers

Writes answers.jsonl, scores.jsonl and report.md to evals/results/<UTC timestamp>/.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from .dataset import QUESTIONS_PATH, EvalItem, load_items
from .scoring import WEIGHTS, score_record

RESULTS_DIR = Path(__file__).with_name("results")


def answer_record(item: EvalItem, ans, seconds: float) -> dict:
    return {
        "id": item.id, "question": item.question, "markdown": ans.markdown,
        "strength": ans.evidence_strength, "spans": ans.spans, "model": ans.model,
        "usage": ans.usage, "seconds": round(seconds, 1),
        "sources": [{"n": s.n, "cited": s.cited, "pmcid": s.meta.get("pmcid"),
                     "authors": s.meta.get("authors", ""), "year": s.meta.get("year"),
                     "title": s.meta.get("title", ""), "design": s.meta.get("design")}
                    for s in ans.sources],
    }


def _avg(rows: list[dict], key: str) -> float | None:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return mean(vals) if vals else None


def _recall_avg(rows: list[dict], key: str) -> float | None:
    vals = [r["recall"][key] for r in rows if r.get("recall")]
    return mean(vals) if vals else None


def _fmt(v, pct=True) -> str:
    if v is None:
        return "–"
    return f"{v:.0%}" if pct else f"{v:.2f}"


def build_report(scores: list[dict], meta: dict) -> str:
    ok = [s for s in scores if "error" not in s]
    errors = [s for s in scores if "error" in s]
    drafts = sum(1 for s in ok if s.get("status") == "draft")
    lines = [f"# Eval report: {meta['started']}", ""]
    lines.append(f"Questions: {len(scores)} · answer model: {meta.get('model') or 'n/a'} · "
                 f"judge: {meta.get('judge') or 'off'}")
    if drafts:
        lines += ["", f"> **{drafts} of {len(ok)} questions are still drafts.** Their answer keys "
                  "haven't been reviewed, so treat correctness scores as provisional."]
    lines += ["", "## Summary", "", "| Metric | Score | What it measures |", "|---|---|---|",
              f"| Composite | {_fmt(_avg(ok, 'composite'))} | Weighted: "
              + ", ".join(f"{k} {w:.0%}" for k, w in WEIGHTS.items()) + " |",
              f"| Correctness | {_fmt(_avg(ok, 'correctness'))} | Judge: bottom line vs answer key |",
              f"| Grounding | {_fmt(_avg(ok, 'grounding'))} | Judge: cited claims supported by their quotes |",
              f"| Citation coverage | {_fmt(_avg(ok, 'coverage'))} | Share of findings text that carries a citation |",
              f"| Evidence rating | {_fmt(_avg(ok, 'rating'))} | Exact = 1, one step off = 0.5 |",
              f"| Key studies retrieved | {_fmt(_recall_avg(ok, 'retrieved'))} | By first author + year |",
              f"| Key studies cited | {_fmt(_recall_avg(ok, 'cited'))} | |"]

    by_topic: dict[str, list[dict]] = defaultdict(list)
    for s in ok:
        by_topic[s["topic"]].append(s)
    lines += ["", "## By topic", "", "| Topic | n | Composite | Correctness | Grounding | Rating |",
              "|---|---|---|---|---|---|"]
    for t, rows in by_topic.items():
        lines.append(f"| {t} | {len(rows)} | {_fmt(_avg(rows, 'composite'))} | "
                     f"{_fmt(_avg(rows, 'correctness'))} | {_fmt(_avg(rows, 'grounding'))} | "
                     f"{_fmt(_avg(rows, 'rating'))} |")

    lines += ["", "## Per question", "",
              "| Question | Composite | Correct | Grounded | Coverage | Rating (got / expected) | Studies retrieved |",
              "|---|---|---|---|---|---|---|"]
    for s in ok:
        rec = s.get("recall")
        lines.append(
            f"| `{s['id']}` | {_fmt(s['composite'])} | {_fmt(s['correctness'])} | {_fmt(s['grounding'])} | "
            f"{_fmt(s['coverage'])} | {s['strength_got'] or 'none'} / {'/'.join(s['strength_expected'])} | "
            f"{_fmt(rec['retrieved']) if rec else '–'} |")

    worst = sorted((s for s in ok if s.get("composite") is not None), key=lambda s: s["composite"])[:5]
    if worst:
        lines += ["", "## Weakest answers", ""]
        for s in worst:
            lines.append(f"### `{s['id']}` ({_fmt(s['composite'])})")
            d = s.get("correctness_detail")
            if d:
                lines.append(f"- Verdict: {d['verdict']}. {d['rationale']}")
                missing = [k["point"] for k in d["key_points"] if k["status"] != "covered"]
                if missing:
                    lines.append("- Missed or partial: " + "; ".join(missing))
                if d.get("violations"):
                    lines.append("- Red flags: " + "; ".join(d["violations"]))
            bad = [c for c in s.get("grounding_detail") or [] if c["verdict"] != "supported"]
            if bad:
                lines.append(f"- {len(bad)} cited claim(s) not fully supported: "
                             + "; ".join(f"#{c['id']} {c['verdict']} ({c['note']})" for c in bad[:4]))
            if s.get("recall") and s["recall"]["missing"]:
                lines.append("- Key studies not retrieved: " + ", ".join(s["recall"]["missing"]))
            lines.append("")
    if errors:
        lines += ["## Errors", ""] + [f"- `{e['id']}`: {e['error']}" for e in errors]
    return "\n".join(lines).rstrip() + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", default=str(QUESTIONS_PATH))
    ap.add_argument("--ids", help="comma-separated question ids")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--reviewed-only", action="store_true", help="skip questions still marked draft")
    ap.add_argument("--answers", help="answers.jsonl from an earlier run; re-score without re-asking")
    ap.add_argument("--no-judge", action="store_true", help="skip the two judge calls per question")
    ap.add_argument("--judge-model", help="model for grading (default: the app's model)")
    ap.add_argument("--out", help="output directory")
    args = ap.parse_args(argv)

    items = load_items(Path(args.questions))
    if args.ids:
        want = set(args.ids.split(","))
        unknown = want - {i.id for i in items}
        if unknown:
            ap.error(f"unknown ids: {', '.join(sorted(unknown))}")
        items = [i for i in items if i.id in want]
    if args.reviewed_only:
        items = [i for i in items if i.status == "reviewed"]
    if args.limit:
        items = items[: args.limit]

    started = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H%M%SZ")
    out = Path(args.out) if args.out else RESULTS_DIR / started
    out.mkdir(parents=True, exist_ok=True)

    cached = {}
    if args.answers:
        for line in Path(args.answers).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                cached[r["id"]] = r

    judge = None
    if not args.no_judge:
        from .judge import ClaudeJudge
        judge = ClaudeJudge(**({"model": args.judge_model} if args.judge_model else {}))

    scores, model = [], None
    with open(out / "answers.jsonl", "w") as fa, open(out / "scores.jsonl", "w") as fs:
        for n, item in enumerate(items, 1):
            print(f"[{n}/{len(items)}] {item.id}", flush=True)
            try:
                rec = cached.get(item.id)
                if rec is None:
                    if args.answers:
                        raise RuntimeError("not in the saved answers file")
                    from liftrag import rag
                    t0 = time.time()
                    rec = answer_record(item, rag.answer_question(item.question), time.time() - t0)
                fa.write(json.dumps(rec, ensure_ascii=False) + "\n"); fa.flush()
                model = model or rec.get("model")
                s = score_record(item, rec, judge)
            except Exception as e:  # keep going; one bad question shouldn't sink the run
                s = {"id": item.id, "topic": item.topic, "error": f"{type(e).__name__}: {e}"}
                print(f"    error: {s['error']}", flush=True)
            fs.write(json.dumps(s, ensure_ascii=False) + "\n"); fs.flush()
            scores.append(s)

    meta = {"started": started, "model": model,
            "judge": (judge.model if judge else None)}
    report = build_report(scores, meta)
    (out / "report.md").write_text(report)
    print("\n" + report.split("## By topic")[0].strip())
    print(f"\nFull report: {out / 'report.md'}")


if __name__ == "__main__":
    main()
