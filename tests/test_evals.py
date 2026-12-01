"""Offline tests for the eval harness: dataset validity, scoring and the report, with a fake judge."""
import json
from types import SimpleNamespace

import pytest

from evals import dataset, run, scoring
from liftrag import rag


def test_question_set_is_valid():
    items = dataset.load_items()
    assert 20 <= len(items) <= 30
    assert sum(i.is_negative_control for i in items) >= 2
    for i in items:
        assert i.question.endswith("?"), i.id


def test_bad_strength_rejected():
    with pytest.raises(ValueError):
        dataset.EvalItem(id="x", topic="t", question="q?", expected_conclusion="c",
                         key_points=["k"], expected_strength=["Very strong"])


@pytest.mark.parametrize("got,expected,score", [
    ("Moderate", ["Moderate"], 1.0),
    ("Strong", ["Moderate"], 0.5),
    ("Limited", ["Strong", "Moderate"], 0.5),
    ("Insufficient", ["Strong"], 0.0),
    (None, ["Limited"], 0.0),
])
def test_rating_score(got, expected, score):
    assert scoring.rating_score(got, expected) == score


SPANS = [
    {"text": "**Bottom line:** failure isn't required for growth when volume is equated.", "cites": []},
    {"text": " Equated-volume trials found similar muscle thickness gains", "cites": [{"n": 1, "quote": "no difference in muscle thickness"}]},
    {"text": ".\n\n### What the studies show\n- ", "cites": []},
    {"text": "Closer proximity to failure was associated with more hypertrophy", "cites": [{"n": 2, "quote": "hypertrophy increased as RIR decreased"}]},
    {"text": ".\n\n### Caveats\n- Most trials lasted 8-12 weeks in untrained adults, which limits transfer.", "cites": []},
    {"text": "\n\n### Evidence strength: Moderate\nSeveral consistent trials.", "cites": []},
]


def test_coverage_ignores_caveats_and_fragments():
    cov = scoring.citation_coverage(SPANS)
    # Only the uncited bottom line counts against coverage; caveats and ".\n\n###" fragments don't.
    bottom = len(scoring._substance(SPANS[0]["text"]))
    cited = len(SPANS[1]["text"].strip()) + len(SPANS[3]["text"])
    assert cov == pytest.approx(cited / (cited + bottom), abs=0.02)
    assert scoring.citation_coverage([{"text": "### Evidence strength: Insufficient", "cites": []}]) is None


def test_cited_claims():
    claims = scoring.cited_claims(SPANS)
    assert [c["id"] for c in claims] == [1, 2]
    assert claims[0]["quotes"] == ["no difference in muscle thickness"]


def test_cited_spans_from_message():
    sources = [rag.Source(1, {"pmcid": "PMC1"}, ["x"]), rag.Source(2, {"pmcid": "PMC2"}, ["y"])]
    msg = SimpleNamespace(content=[
        SimpleNamespace(type="thinking"),
        SimpleNamespace(type="text", text="Claim", citations=[SimpleNamespace(document_index=1, cited_text="q")]),
        SimpleNamespace(type="text", text=" plain", citations=None),
    ])
    assert rag.cited_spans(msg, sources) == [{"text": "Claim", "cites": [{"n": 2, "quote": "q"}]},
                                             {"text": " plain", "cites": []}]


def _item(**kw):
    base = dict(id="failure-hypertrophy", topic="failure", question="Is failure needed?",
                expected_conclusion="No.", key_points=["similar growth"], must_not_claim=["failure required"],
                expected_strength=["Moderate"],
                key_studies=[{"author": "Grgic", "year": 2022}, {"author": "Sødal", "year": 2023}])
    base.update(kw)
    return dataset.EvalItem(**base)


def test_study_recall_matches_author_and_year():
    sources = [{"authors": "Grgic J, Schoenfeld BJ", "year": 2022, "cited": True},
               {"authors": "Sodal LK, Kristiansen M", "year": 2023, "cited": False},
               {"authors": "Grgic J", "year": 2018, "cited": True}]
    r = scoring.study_recall(_item(), sources)
    assert r["retrieved"] == 1.0 and r["cited"] == 0.5 and r["missing"] == []


class FakeJudge:
    model = "fake"

    def __init__(self, verdict="correct", violations=()):
        self.verdict, self.violations = verdict, list(violations)

    def correctness(self, item, md):
        return {"key_points": [{"point": p, "status": "covered"} for p in item.key_points],
                "violations": self.violations, "verdict": self.verdict, "rationale": "ok"}

    def grounding(self, question, claims):
        return [{"id": c["id"], "verdict": "supported" if c["id"] == 1 else "partial", "note": ""} for c in claims]


def _record():
    return {"id": "failure-hypertrophy", "markdown": "...", "strength": "Moderate", "spans": SPANS,
            "sources": [{"n": 1, "authors": "Grgic J", "year": 2022, "cited": True}]}


def test_score_record_with_judge():
    s = scoring.score_record(_item(), _record(), FakeJudge())
    assert s["correctness"] == 1.0 and s["grounding"] == 0.75 and s["rating"] == 1.0
    assert s["composite"] == pytest.approx(0.5 * 1 + 0.3 * 0.75 + 0.2 * 1)


def test_red_flag_caps_correctness():
    s = scoring.score_record(_item(), _record(), FakeJudge(violations=["failure required"]))
    assert s["correctness"] == 0.5


def test_decline_is_correct_only_for_negative_controls():
    neg = _item(expected_strength=["Insufficient"], key_studies=[])
    assert scoring.correctness_score({"verdict": "declined"}, neg) == 1.0
    assert scoring.correctness_score({"verdict": "declined"}, _item()) == 0.0


def test_run_rescore_from_saved_answers(tmp_path, monkeypatch):
    answers = tmp_path / "answers.jsonl"
    answers.write_text(json.dumps(_record()) + "\n")
    import evals.judge
    monkeypatch.setattr(evals.judge, "ClaudeJudge", lambda **kw: FakeJudge())
    out = tmp_path / "out"
    run.main(["--ids", "failure-hypertrophy,rep-tempo", "--answers", str(answers), "--out", str(out)])
    report = (out / "report.md").read_text()
    assert "still drafts" in report and "`failure-hypertrophy`" in report
    assert "`rep-tempo`: RuntimeError: not in the saved answers file" in report
    scores = [json.loads(l) for l in (out / "scores.jsonl").read_text().splitlines()]
    assert scores[0]["composite"] > 0.9 and "error" in scores[1]
