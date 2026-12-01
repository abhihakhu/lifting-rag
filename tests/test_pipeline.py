"""Offline tests: parsing, design classification, chunking, retrieval and citation rendering.
The retrieval test embeds with Chroma's local ONNX model (downloaded once)."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from liftrag import corpus, index, rag

HERE = Path(__file__).parent


def test_parse_jats_sections_and_filters():
    secs = corpus.parse_jats((HERE / "sample_jats.xml").read_bytes())
    titles = [s["title"] for s in secs]
    assert "Methods > Participants" in titles
    assert not any("References" in t for t in titles)
    intro = next(s for s in secs if s["title"] == "Introduction")["text"]
    assert "[1]" not in intro and "(2, 3)" not in intro and "( , )" not in intro
    part = next(s for s in secs if s["title"] == "Methods > Participants")["text"]
    assert "999" not in part  # table body dropped
    assert any(s["title"] == "Table and figure captions" for s in secs)


@pytest.mark.parametrize("title,expected", [
    ("Resistance training volume and hypertrophy: a systematic review and meta-analysis", "Meta-analysis"),
    ("Effects of training to failure: a randomized trial in trained men", "Randomized controlled trial"),
    ("A within-subject comparison of high vs low load", "Controlled / within-subject trial"),
    ("Hypertrophy training: a narrative review", "Narrative review / position stand"),
])
def test_classify_design(title, expected):
    assert corpus.classify_design(title, "", [])[0] == expected


def test_split_text_sizes():
    text = "\n\n".join(["Sentence number %d is here. " % i * 8 for i in range(30)])
    chunks = index.split_text(text, size=500, overlap=80)
    assert len(chunks) > 5
    assert all(len(c) <= 500 * 1.6 for c in chunks)


def _paper(pmcid, title, abstract, design="Randomized controlled trial", rank=3):
    return corpus.Paper(pmcid=pmcid, title=title, authors="Smith J, Lee K", year=2021, journal="J Test",
                        doi="", pub_types=[], abstract=abstract, design=design, design_rank=rank, sections=[])


@pytest.fixture(scope="module")
def collection(tmp_path_factory):
    col = index.get_collection(tmp_path_factory.mktemp("chroma"))
    papers = [
        _paper("PMC1", "Training to failure and muscle hypertrophy",
               "Training to momentary failure did not produce greater muscle growth than stopping short when volume was equated."),
        _paper("PMC2", "Weekly set volume and hypertrophy: a meta-analysis",
               "Higher weekly set volumes produced greater increases in muscle size in a dose-response manner.",
               "Meta-analysis", 1),
        _paper("PMC3", "Protein intake and swimming performance",
               "Protein supplementation did not change 100 m swim times in adolescent swimmers."),
    ]
    index.index_papers(papers, col)
    return col


def test_retrieval_ranks_relevant_paper_first(collection):
    hits = rag.retrieve(["is training to failure necessary for growth?"], top_k=3, collection=collection, reranker=None)
    assert hits[0].meta["pmcid"] == "PMC1"
    hits = rag.retrieve(["how many sets per week for hypertrophy"], top_k=3, collection=collection, reranker=None)
    assert hits[0].meta["pmcid"] == "PMC2"


def test_render_citations_and_strength():
    sources = [rag.Source(1, {"pmcid": "PMC1"}, ["x"]), rag.Source(2, {"pmcid": "PMC2"}, ["y"])]
    msg = SimpleNamespace(content=[
        SimpleNamespace(type="thinking", text=""),
        SimpleNamespace(type="text", text="**Bottom line:** failure isn't required.", citations=None),
        SimpleNamespace(type="text", text=" Equated volume gave similar growth",
                        citations=[SimpleNamespace(document_index=0), SimpleNamespace(document_index=0)]),
        SimpleNamespace(type="text", text=".\n\n### Evidence strength: Moderate\nSeveral trials.", citations=None),
    ])
    md = rag.render_with_citations(msg, sources)
    assert "similar growth [1]." in md
    assert sources[0].cited and not sources[1].cited
    assert rag.parse_strength(md) == "Moderate"
    assert rag.parse_strength("**Evidence strength:** Limited") == "Limited"


def test_document_blocks_shape():
    s = rag.Source(1, {"pmcid": "PMC1", "authors": "Smith J, Lee K", "year": 2021, "title": "T",
                       "design": "Meta-analysis", "journal": "J"}, ["[Abstract]\ntext"])
    b = rag.document_blocks([s])[0]
    assert b["type"] == "document" and b["citations"] == {"enabled": True}
    assert b["title"].startswith("[1] Smith J et al. (2021): T")


def test_snapshot_round_trip(tmp_path):
    from liftrag import snapshot
    p = corpus.Paper(pmcid="PMC1", title="T", authors="A, B", year=2020, journal="J", doi="",
                     pub_types=["Journal Article"], abstract="Abstract text.",
                     sections=[{"title": "Methods", "text": "Some methods."}])
    path = tmp_path / "s.jsonl.gz"
    assert snapshot.export([p], path) == 1
    first = path.read_bytes()
    snapshot.export([p], path)
    assert path.read_bytes() == first  # deterministic, so git only sees real changes
    assert snapshot.load(path) == [p]
