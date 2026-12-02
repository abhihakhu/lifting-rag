"""Offline tests for SportRxiv, PDF upload and incremental refresh (no network)."""
import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

from liftrag import config, corpus, index, pdfs, refresh, sportrxiv

from .make_pdf import make_pdf

FIX = Path(__file__).parent / "fixtures"

HEADER = "SportRxiv preprint - not peer reviewed"
PAPER_PAGES = [
    [HEADER, "Effects of lengthened partial repetitions on quadriceps hypertrophy",
     "Alex Kim, Sam Ortiz", "University of Somewhere, 2025", "Abstract",
     "Twenty trained adults trained one leg with lengthened partials and the other with full",
     "range of motion for eight weeks. Muscle thickness increased similarly in both legs.", "1. Introduction",
     "Range of motion is a commonly manipulated variable in resistance training. Partial repe-",
     "titions at long muscle lengths may produce similar growth to full range of motion.", "1"],
    [HEADER, "2. Methods", "2.1 Participants",
     "Twenty resistance-trained adults were randomized to a within-subject design with each leg",
     "assigned to a condition. Training was performed twice weekly for eight weeks.", "Results",
     "Vastus lateralis thickness increased by 7.1 percent with partials and 6.8 percent with full range.",
     "2"],
    [HEADER, "Discussion",
     "Lengthened partials were not inferior to full range of motion for quadriceps growth in this sample.",
     "References", "1. Pedrosa GF et al. Partial range of motion training. 2022.", "3"],
]


@pytest.fixture
def tmp_data(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PAPERS_DIR", tmp_path / "papers")
    monkeypatch.setattr(config, "UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr(config, "REFRESH_STATE", tmp_path / "refresh_state.json")
    return tmp_path


@pytest.fixture(scope="module")
def collection(tmp_path_factory):
    return index.get_collection(tmp_path_factory.mktemp("chroma"))


# --- PDF parsing -------------------------------------------------------------
def test_parse_pdf_sections_headers_and_hyphenation():
    pages, _ = pdfs.read_pdf(make_pdf(PAPER_PAGES))
    abstract, sections, front = pdfs.parse_pdf_text(pages)
    titles = [s["title"] for s in sections]
    assert abstract.startswith("Twenty trained adults")
    # "2. Methods" has no text of its own before "2.1 Participants", so it is dropped.
    assert titles == ["Introduction", "Participants", "Results", "Discussion"]
    text = " ".join(s["text"] for s in sections)
    assert "repetitions at long" in text          # "repe-\ntitions" re-joined
    assert HEADER not in text and HEADER not in front   # running header removed
    assert "Pedrosa" not in text                   # references dropped
    assert front.startswith("Effects of lengthened partial repetitions")


def test_pdf_to_paper_guesses_metadata():
    p = pdfs.pdf_to_paper(make_pdf(PAPER_PAGES), filename="kim.pdf")
    assert p.pmcid.startswith("PDF-") and p.source == "Uploaded PDF"
    assert p.title.startswith("Effects of lengthened partial repetitions on quadriceps hypertrophy")
    assert p.year == 2025
    assert p.url == ""
    # Metadata given by the user wins, and a DOI becomes the link.
    p = pdfs.pdf_to_paper(make_pdf(PAPER_PAGES), title="My title", year=2020, doi="10.1/x")
    assert (p.title, p.year, p.url) == ("My title", 2020, "https://doi.org/10.1/x")


def test_pdf_info_title_used_when_sensible():
    p = pdfs.pdf_to_paper(make_pdf(PAPER_PAGES, title="Lengthened partials and quadriceps growth"))
    assert p.title == "Lengthened partials and quadriceps growth"
    p = pdfs.pdf_to_paper(make_pdf(PAPER_PAGES, title="Microsoft Word - draft3.docx"))
    assert p.title.startswith("Effects of lengthened")


def test_add_pdf_saves_indexes_and_replaces(tmp_data, collection):
    data = make_pdf(PAPER_PAGES)
    p = pdfs.add_pdf(data, filename="kim.pdf", collection=collection)
    assert (config.UPLOADS_DIR / f"{p.pmcid}.pdf").exists()
    assert corpus.load_all()[0].source == "Uploaded PDF"
    n1 = len(collection.get(where={"pmcid": p.pmcid})["ids"])
    assert n1 > 0
    pdfs.add_pdf(data, filename="kim.pdf", collection=collection)  # same file again: no duplicates
    assert len(collection.get(where={"pmcid": p.pmcid})["ids"]) == n1
    meta = collection.get(where={"pmcid": p.pmcid})["metadatas"][0]
    assert meta["source"] == "Uploaded PDF"


def test_add_pdf_rejects_textless_pdf(tmp_data, collection):
    with pytest.raises(ValueError):
        pdfs.add_pdf(make_pdf([[""]]), collection=collection)


# --- SportRxiv ---------------------------------------------------------------
def test_parse_oai_pages():
    recs, token = sportrxiv.parse_page((FIX / "sportrxiv_page1.xml").read_bytes())
    assert token == "tok123" and len(recs) == 2
    r = recs[0]
    assert r.paper_id == "SRXIV-512" and r.doi == "10.51224/SRXIV.512"
    assert r.landing_url.endswith("/preprint/view/512")
    assert sportrxiv.pdf_url(r) == "https://sportrxiv.org/index.php/server/preprint/download/512/1031"
    recs2, token2 = sportrxiv.parse_page((FIX / "sportrxiv_page2.xml").read_bytes())
    assert token2 is None and recs2[0].deleted
    assert sportrxiv.parse_page((FIX / "sportrxiv_empty.xml").read_bytes()) == ([], None)


def test_relevance_filter_and_paper_fields():
    recs, _ = sportrxiv.parse_page((FIX / "sportrxiv_page1.xml").read_bytes())
    recs2, _ = sportrxiv.parse_page((FIX / "sportrxiv_page2.xml").read_bytes())
    assert [sportrxiv.is_relevant(r) for r in recs + recs2] == [True, False, False, True]
    p = sportrxiv.record_to_paper(recs[0])
    assert p.authors == "Robinson ZP, Pelland J"
    assert p.year == 2026 and p.design == "Meta-analysis"
    assert p.journal == config.SPORTRXIV_JOURNAL and p.source == "SportRxiv"
    assert p.url == "https://sportrxiv.org/index.php/server/preprint/view/512"


def test_pdf_url_falls_back_to_landing_page_meta(monkeypatch):
    r = sportrxiv.Record("oai:x:article/9", identifiers=["https://sportrxiv.org/index.php/server/preprint/view/9"])
    html = '<meta name="citation_pdf_url" content="https://sportrxiv.org/index.php/server/preprint/view/9/77"/>'
    monkeypatch.setattr(corpus, "_get", lambda url, params=None: SimpleNamespace(text=html))
    assert sportrxiv.pdf_url(r) == "https://sportrxiv.org/index.php/server/preprint/download/9/77"


# --- Fake network for refresh -----------------------------------------------
class FakeNet:
    """Serves the OAI fixtures, a PDF for the galley link, and Europe PMC search results."""

    def __init__(self):
        self.calls = []
        self.epmc_hits = [{"pmcid": "PMC100", "title": "High-load vs low-load training and hypertrophy",
                           "authorString": "Ng A, Wu B", "pubYear": "2026", "abstractText": "Randomized trial.",
                           "pubTypeList": {"pubType": ["Randomized Controlled Trial"]}}]

    def get(self, url, params=None, tries=4):
        self.calls.append((url, dict(params or {})))
        if url == config.SPORTRXIV_OAI:
            name = "sportrxiv_page2.xml" if params.get("resumptionToken") else "sportrxiv_page1.xml"
            return SimpleNamespace(content=(FIX / name).read_bytes())
        if "/preprint/download/" in url:
            return SimpleNamespace(content=make_pdf(PAPER_PAGES))
        if "/preprint/view/" in url:
            return SimpleNamespace(text="<html></html>")
        if url.endswith("/search"):
            return SimpleNamespace(json=lambda: {"resultList": {"result": self.epmc_hits}})
        if url.endswith("/fullTextXML"):
            return SimpleNamespace(content=(Path(__file__).parent / "sample_jats.xml").read_bytes())
        raise AssertionError(f"unexpected url {url}")


@pytest.fixture
def net(monkeypatch):
    fake = FakeNet()
    monkeypatch.setattr(corpus, "_get", fake.get)
    monkeypatch.setattr(refresh.time, "sleep", lambda s: None)
    monkeypatch.setattr(config, "SEED_QUERIES", ['"resistance training" AND hypertrophy'])
    return fake


def test_first_run_pulls_everything_and_records_state(tmp_data, net, collection):
    counts = refresh.run(incremental=False, collection=collection, log=lambda *a: None)
    assert counts == {"europepmc": 1, "sportrxiv": 2}
    ids = {p.pmcid for p in corpus.load_all()}
    assert ids == {"PMC100", "SRXIV-512", "SRXIV-514"}
    srx = next(p for p in corpus.load_all() if p.pmcid == "SRXIV-512")
    assert srx.sections, "full text parsed from the galley PDF"
    assert "SRXIV-514" in {m["pmcid"] for m in collection.get(where={"source": "SportRxiv"})["metadatas"]}
    state = json.loads(config.REFRESH_STATE.read_text())
    assert state == {"europepmc": date.today().isoformat(), "sportrxiv": date.today().isoformat()}
    # No date filter on a full run.
    assert not any("FIRST_IDATE" in p.get("query", "") for _, p in net.calls)
    assert not any("from" in p for u, p in net.calls if u == config.SPORTRXIV_OAI)


def test_incremental_run_uses_saved_dates_and_skips_known(tmp_data, net, collection):
    refresh.save_state({"europepmc": "2026-11-10", "sportrxiv": "2026-11-10"})
    corpus.save(sportrxiv.record_to_paper(sportrxiv.parse_page(
        (FIX / "sportrxiv_page1.xml").read_bytes())[0][0]))       # SRXIV-512 already saved
    counts = refresh.run(collection=collection, log=lambda *a: None)
    assert counts == {"europepmc": 1, "sportrxiv": 1}
    q = next(p["query"] for u, p in net.calls if u.endswith("/search"))
    assert "FIRST_IDATE:[2026-11-03 TO 3000-12-31]" in q      # 7 days of overlap
    oai = next(p for u, p in net.calls if u == config.SPORTRXIV_OAI)
    assert oai["from"] == "2026-11-03"
    # Nothing new on a second pass.
    assert refresh.run(collection=collection, log=lambda *a: None) == {"europepmc": 0, "sportrxiv": 0}


def test_failing_source_keeps_its_old_date(tmp_data, net, collection, monkeypatch):
    refresh.save_state({"europepmc": "2026-11-10", "sportrxiv": "2026-11-10"})

    def boom(*a, **k):
        raise RuntimeError("SportRxiv down")
    monkeypatch.setattr(sportrxiv, "list_records", boom)
    counts = refresh.run(collection=collection, log=lambda *a: None)
    assert counts == {"europepmc": 1, "sportrxiv": -1}
    state = refresh.load_state()
    assert state["sportrxiv"] == "2026-11-10" and state["europepmc"] == date.today().isoformat()


def test_old_paper_json_without_new_fields_still_loads(tmp_data):
    config.PAPERS_DIR.mkdir(parents=True)
    old = {"pmcid": "PMC9", "title": "T", "authors": "A B", "year": 2020, "journal": "J", "doi": "",
           "pub_types": [], "abstract": "x", "design": "Unclassified", "design_rank": 7, "sections": []}
    (config.PAPERS_DIR / "PMC9.json").write_text(json.dumps(old))
    p = corpus.load_all()[0]
    assert p.source == "Europe PMC" and p.url == "https://pmc.ncbi.nlm.nih.gov/articles/PMC9/"
