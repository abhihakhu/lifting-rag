"""Offline tests for structured program input and the disagreement view (no API calls)."""
from types import SimpleNamespace

import pandas as pd
import pytest

from liftrag import disagreement as dis
from liftrag import program_input as pi
from liftrag import rag


# --- Structured program input ------------------------------------------------
@pytest.mark.parametrize("raw,expected", [
    ("3", 3), ("3-4", 3.5), ("3 to 5", 4), ("2+1", 3), ("4 sets", 4), ("3x8", 3), ("", None), ("some", None),
])
def test_parse_sets(raw, expected):
    assert pi.parse_sets(raw) == expected


def test_parse_muscles_weights():
    assert pi.parse_muscles("Chest, triceps:0.5; front delts 0.5") == {"chest": 1, "triceps": 0.5, "front delts": 0.5}
    assert pi.parse_muscles("") == {}


def test_template_counts_weekly_sets_and_frequency():
    sp = pi.from_dataframe(pi.template_dataframe(), goal="Hypertrophy")
    assert sp.days == ["Mon Upper", "Tue Lower"]
    assert sp.fully_tagged and not sp.warnings
    doses = {d["muscle"]: d for d in sp.muscle_doses()}
    assert doses["glutes"]["weekly_hard_sets"] == 4.5          # 3 squat + 0.5 * 3 RDL
    assert doses["glutes"]["sessions_per_week"] == 1
    assert doses["triceps"]["weekly_hard_sets"] == 1.5
    text = sp.to_text()
    assert text.startswith("Structured program") and "Training days per week: 2" in text
    assert "| Bench press | 3 | 6-8 | 2 RIR | 3 min | chest, triceps x0.5, front delts x0.5 | - |" in text


def test_csv_with_messy_headers_semicolons_and_extra_columns():
    csv = ("Session;Movement;Working sets;Rep range;RPE;Load\n"
           "Day A;Squat;3-4;5;8;100 kg\n"
           ";Leg press;3;10;9;\n"
           "Day B;Squat;3;5;8;102.5 kg\n"
           ";;;;;\n").encode()
    sp = pi.from_dataframe(pi.read_table(csv, "prog.csv"))
    assert [r.day for r in sp.rows] == ["Day A", "Day A", "Day B"]   # blank day inherits; blank row dropped
    assert sp.rows[0].sets == 3.5 and sp.rows[0].effort == "8"
    assert sp.rows[0].notes == "Load: 100 kg"
    assert any("Extra columns" in w for w in sp.warnings)
    assert not sp.fully_tagged


def test_excel_upload(tmp_path):
    path = tmp_path / "p.xlsx"
    pi.template_dataframe().to_excel(path, index=False)
    sp = pi.load_file(str(path))
    assert len(sp.rows) == 6 and sp.fully_tagged


def test_missing_exercise_column_is_a_clear_error():
    with pytest.raises(ValueError, match="Exercise column"):
        pi.from_dataframe(pd.DataFrame({"Day": ["A"], "Sets": ["3"]}))


def test_partial_tags_and_unreadable_sets_warn():
    df = pd.DataFrame({"Exercise": ["Curl", "Dip"], "Sets": ["lots", "3"], "Muscles": ["biceps", ""]})
    sp = pi.from_dataframe(df)
    assert any("couldn't read sets" in w for w in sp.warnings)
    assert any("no Muscles tag" in w for w in sp.warnings)


def test_critique_uses_tagged_volume(monkeypatch):
    sp = pi.from_dataframe(pi.template_dataframe())
    seen = {}
    fake_summary = rag.ProgramSummary(
        goal="Hypertrophy", lifter_level_guess="unclear", days_per_week=5, split="upper/lower",
        muscles=[rag.MuscleDose(muscle="chest", weekly_hard_sets=99, sessions_per_week=9)], rep_ranges="",
        proximity_to_failure="", progression_scheme="", rest_periods="",
        unclear_points=["Assumed 3 sets"], search_queries=["q"])
    monkeypatch.setattr(rag, "summarize_program", lambda text: (seen.setdefault("text", text), fake_summary)[1])
    src = rag.Source(1, {"pmcid": "PMC1", "authors": "A", "year": 2020, "title": "T", "design": "RCT", "journal": "J"}, ["x"])
    monkeypatch.setattr(rag, "retrieve", lambda *a, **k: [])
    monkeypatch.setattr(rag, "group_sources", lambda hits: [src])

    def fake_generate(system, content):
        seen["prompt"] = content[-1]["text"]
        return SimpleNamespace(content=[SimpleNamespace(type="text", text="ok", citations=None)], model="m",
                               usage=SimpleNamespace(input_tokens=1, output_tokens=1))
    monkeypatch.setattr(rag, "_generate", fake_generate)
    ans = rag.critique_program(sp)
    assert seen["text"].startswith("Structured program")
    assert "structured table" in seen["prompt"]
    chest = next(m for m in ans.extracted["muscles"] if m["muscle"] == "chest")
    assert chest["weekly_hard_sets"] == 3 and ans.extracted["days_per_week"] == 2
    assert "Assumed 3 sets" not in ans.extracted["unclear_points"]


# --- Disagreement view -------------------------------------------------------
PASSAGES_1 = ["[Methods]\nTwenty-one resistance-trained men (n = 21) trained to momentary muscular failure for 8 weeks."]
PASSAGES_2 = ["[Results]\nThe non-failure group showed similar increases in quadriceps CSA (p = 0.42) "
              "compared with the failure group."]


def test_quote_verification_tolerates_formatting():
    assert dis.quote_in_passages("twenty-one resistance–trained men (n = 21)", PASSAGES_1)
    assert dis.quote_in_passages("“The non-failure group showed similar increases ... compared with the failure group.”",
                                 PASSAGES_2)
    assert not dis.quote_in_passages("failure doubled hypertrophy in trained men", PASSAGES_1)
    assert not dis.quote_in_passages("n = 21", PASSAGES_1)   # too short to verify


def _finding(ref, n, quote):
    return dis.StudyFinding(ref=ref, design="RCT", sample_size=n, sample_note="x", population="trained men",
                            duration="8 weeks", outcome="CSA", finding="f", quote=quote)


def _sources():
    meta = {"authors": "Smith J, Lee K", "year": 2021, "title": "T", "url": "u", "journal": "J", "design": "RCT"}
    return [rag.Source(1, {**meta, "pmcid": "PMC1"}, PASSAGES_1), rag.Source(2, {**meta, "pmcid": "PMC2"}, PASSAGES_2),
            rag.Source(3, {**meta, "pmcid": "PMC3"}, ["unrelated"])]


def _report():
    return dis.DisagreementReport(
        contested=True,
        sides=[dis.Side(position="Failure helps", summary="s", studies=[
                   _finding(1, 21, "resistance-trained men (n = 21) trained to momentary muscular failure"),
                   _finding(7, 40, "made up")]),
               dis.Side(position="No difference", summary="s", studies=[
                   _finding(2, None, "showed similar increases in quadriceps CSA (p = 0.42)"),
                   _finding(1, 21, "this sentence is not in the paper at all")])],
        why_they_differ=["volume equated in one"], what_would_settle_it="a bigger trial", bottom_line="b",
        evidence_strength="limited", unused_refs=[3])


def test_check_report_drops_unknown_refs_and_flags_quotes():
    sources = _sources()
    sides, dropped = dis.check_report(_report(), sources)
    assert len(sides) == 2 and len(dropped) == 1 and dropped[0].startswith("[7]")
    assert [s.quote_verified for s in sides[0].studies] == [True]
    assert [s.quote_verified for s in sides[1].studies] == [True, False]
    assert sides[0].n_label() == "1 study · 21 participants"
    assert sides[1].n_label() == "2 studies · 21 participants (+1 with n not stated)"
    assert [s.cited for s in sources] == [True, True, False]


def test_analyze_end_to_end_with_fake_model(monkeypatch):
    monkeypatch.setattr(dis.rag, "retrieve", lambda queries, **k: (
        _ for _ in ()).throw(AssertionError) if len(queries) != 3 else [])
    monkeypatch.setattr(dis.rag, "group_sources", lambda hits: _sources())
    captured = {}

    def fake_parse(**kw):
        captured.update(kw)
        return SimpleNamespace(stop_reason="end_turn", parsed_output=_report(), model="m",
                               usage=SimpleNamespace(input_tokens=5, output_tokens=7))
    monkeypatch.setattr(dis.rag, "client", lambda: SimpleNamespace(beta=SimpleNamespace(
        messages=SimpleNamespace(parse=fake_parse))))
    ans = dis.analyze("does failure training build more muscle?")
    docs = [b for b in captured["messages"][0]["content"] if b["type"] == "document"]
    assert docs and all(b["citations"] == {"enabled": False} for b in docs)
    assert captured["output_format"] is dis.DisagreementReport
    assert ans.contested and ans.evidence_strength == "Limited" and ans.unverified == 1
    md = ans.to_markdown()
    assert "### A. Failure helps  (1 study · 21 participants)" in md
    assert "quote not found" in md and "### Evidence strength: Limited" in md


def test_uncontested_single_side_is_not_reported_as_conflict():
    r = _report()
    r.sides = r.sides[:1]
    sides, _ = dis.check_report(r, _sources())
    ans = dis.DisagreementAnswer("q", r.contested and len(sides) > 1, sides, [], "", "b", "Moderate", _sources())
    assert not ans.contested
    assert "don't meaningfully disagree" in ans.to_markdown()
