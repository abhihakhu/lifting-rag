"""Offline tests for study-design typing and hybrid retrieval. No network: the
cross-encoder is replaced by fakes or a tiny ONNX model built in the test."""
import json
from dataclasses import asdict
from pathlib import Path

import pytest

from liftrag import config, corpus, index, rag, search

HERE = Path(__file__).parent
RECORDS = json.loads((HERE / "fixtures" / "epmc_records.json").read_text())


# --- Study design from publication types ---------------------------------------
@pytest.mark.parametrize("title,abstract,pub_types,label,basis", [
    # Specific PubMed tags win over keywords in the abstract.
    ("Failure training in trained men", "Earlier meta-analyses disagree.",
     ["Randomized Controlled Trial", "Journal Article"], "Randomized controlled trial", "PubMed publication type"),
    ("Some trial", "", ["Meta-Analysis", "Systematic Review", "Review"], "Meta-analysis", "PubMed publication type"),
    ("Cohort of lifters", "", ["Observational Study"], "Observational study", "PubMed publication type"),
    # Systematic Review tag + title saying meta-analysis -> meta-analysis.
    ("Volume and hypertrophy: a systematic review and meta-analysis", "",
     ["Systematic Review", "Review"], "Meta-analysis", "PubMed type + title"),
    # Generic "Review" tag: title can upgrade it, abstract cannot.
    ("Protein and hypertrophy: a meta-analysis", "", ["Review"], "Meta-analysis", "PubMed type + title"),
    ("Hypertrophy training explained", "We review randomized trials.", ["Review"],
     "Narrative review / position stand", "PubMed publication type"),
    # Generic "Clinical Trial" tag upgraded by randomization wording, nothing stronger.
    ("Tempo and strength", "Participants were randomly assigned to groups.", ["Clinical Trial"],
     "Randomized controlled trial", "PubMed type + title"),
    ("Tempo and strength", "A meta-analysis is planned.", ["Clinical Trial"],
     "Controlled / within-subject trial", "PubMed publication type"),
    # No useful tags: keyword guess, then unknown.
    ("A randomized trial of rest intervals", "", ["Journal Article"], "Randomized controlled trial", "keyword guess"),
    ("Squat depth notes", "Nothing about design.", [], "Unclassified", "unknown"),
    ("Sets per week", "", ["systematic-review"], "Systematic review", "PubMed publication type"),
])
def test_classify_design_from_pub_types(title, abstract, pub_types, label, basis):
    got_label, rank, got_basis = corpus.classify_design_detailed(title, abstract, pub_types)
    assert (got_label, got_basis) == (label, basis)
    assert corpus.DESIGN_LABELS[rank] == label


def test_record_to_paper_uses_europe_pmc_pub_types():
    got = {r["pmcid"]: corpus.record_to_paper(r) for r in RECORDS}
    assert (got["PMC9000001"].design, got["PMC9000001"].design_basis) == ("Meta-analysis", "PubMed type + title")
    assert got["PMC9000002"].design == "Randomized controlled trial"       # not fooled by "meta-analyses"
    assert got["PMC9000003"].design == "Narrative review / position stand"  # not fooled by "randomized"
    assert (got["PMC9000004"].design, got["PMC9000004"].design_basis) == ("Randomized controlled trial", "keyword guess")


def test_load_all_reclassifies_old_saved_papers(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PAPERS_DIR", tmp_path)
    old = asdict(corpus.record_to_paper(RECORDS[1]))
    old.update(design="Meta-analysis", design_rank=1)   # wrong label from the old keyword classifier
    del old["design_basis"]                             # saved before the field existed
    (tmp_path / "PMC9000002.json").write_text(json.dumps(old))
    (p,) = corpus.load_all()
    assert (p.design, p.design_rank, p.design_basis) == ("Randomized controlled trial", 3, "PubMed publication type")


def test_design_basis_reaches_index_and_prompt():
    p = corpus.record_to_paper(RECORDS[0])
    meta = index.paper_chunks(p)[0][2]
    assert meta["design_basis"] == "PubMed type + title"
    block = rag.document_blocks([rag.Source(1, meta, ["x"])])[0]
    assert "Meta-analysis (source: PubMed type + title" in block["context"]


# --- Keyword side ----------------------------------------------------------------
def test_tokenize_and_expand():
    assert "1rm" in search.tokenize("Squat 1-RM improved") and "1rm" in search.tokenize("1 RM")
    assert search.tokenize("Weekly sets") == ["weekly", "set"]
    q = search.expand_query("Is 0 RIR better than 3 RIR?")
    assert "repetitions in reserve" in q
    assert search.expand_query("repetitions in reserve and growth").endswith("rir")


def test_bm25_prefers_exact_term():
    docs = ["Participants trained at 2 RIR on every set.",
            "Muscle growth was measured with ultrasound after training.",
            "Protein intake and swimming."]
    bm = search.BM25(["a", "b", "c"], docs, [{}, {}, {}])
    assert bm.search(search.expand_query("RIR"), 3)[0] == 0
    assert bm.search("swimming protein", 3)[0] == 2
    assert bm.search("deadlift", 3) == []


def test_rrf_rewards_agreement():
    fused = search.rrf([["x", "y", "z"], ["y", "q"]])
    assert max(fused, key=fused.get) == "y"


# --- Hybrid retrieval over a real Chroma collection ---------------------------------
def _paper(pmcid, title, abstract, rank):
    return corpus.Paper(pmcid=pmcid, title=title, authors="Smith J, Lee K", year=2021, journal="J Test",
                        doi="", pub_types=[], abstract=abstract, design=corpus.DESIGN_LABELS[rank],
                        design_rank=rank, sections=[])


@pytest.fixture(scope="module")
def collection(tmp_path_factory):
    col = index.get_collection(tmp_path_factory.mktemp("chroma_hybrid"))
    index.index_papers([
        _paper("RCT", "Effects of resistance training on quadriceps",
               "Lifters trained at 0 RIR or 3 RIR for eight weeks; growth was similar.", 3),
        _paper("MA", "Weekly set volume and hypertrophy: a meta-analysis",
               "Higher weekly set volumes produced greater increases in muscle size.", 1),
        _paper("RCT2", "Weekly set volume in trained men: a randomized trial",
               "Higher weekly set volumes produced greater increases in muscle size.", 3),
        _paper("SWIM", "Protein intake and swimming performance",
               "Protein supplementation did not change 100 m swim times.", 7),
    ], col)
    return col


class FakeReranker:
    def __init__(self, fn):
        self.fn, self.calls = fn, []

    def score(self, query, passages):
        self.calls.append(query)
        return [self.fn(query, p) for p in passages]


def test_hybrid_finds_abbreviation_without_reranker(collection):
    hits = rag.retrieve(["Does 0 RIR beat 3 RIR for growth?"], top_k=2, collection=collection, reranker=None)
    assert hits[0].meta["pmcid"] == "RCT"


def test_design_weight_breaks_ties_toward_meta_analysis(collection):
    same = FakeReranker(lambda q, p: 0.8)
    hits = rag.retrieve(["how many sets per week for hypertrophy"], top_k=4, collection=collection, reranker=same)
    assert [h.meta["pmcid"] for h in hits[:1]] == ["MA"]
    assert hits[0].score == pytest.approx(0.8 * 1.2)


def test_reranker_relevance_beats_design(collection):
    # An irrelevant meta-analysis must not outrank a relevant trial.
    rr = FakeReranker(lambda q, p: 0.9 if "RIR" in p else 0.02)
    hits = rag.retrieve(["is training to failure necessary"], top_k=4, collection=collection, reranker=rr)
    assert hits[0].meta["pmcid"] == "RCT"
    assert rr.calls == ["is training to failure necessary"]


def test_multi_query_keeps_best_score_per_chunk(collection):
    rr = FakeReranker(lambda q, p: 0.9 if ("swim" in q and "swim" in p.lower()) else 0.1)
    hits = rag.retrieve(["weekly sets", "protein and swimming"], top_k=4, collection=collection, reranker=rr)
    assert hits[0].meta["pmcid"] == "SWIM"
    assert len({h.id for h in hits}) == len(hits)


def test_keyword_index_rebuilds_when_collection_grows(tmp_path):
    col = index.get_collection(tmp_path)
    index.index_papers([_paper("A", "Rest intervals", "Two minutes of rest between sets.", 3)], col)
    n1 = len(search.keyword_index(col).ids)
    index.index_papers([_paper("B", "Tempo", "Slow eccentrics.", 3)], col)
    assert len(search.keyword_index(col).ids) > n1


def test_empty_collection_returns_nothing(tmp_path):
    assert rag.retrieve(["anything"], collection=index.get_collection(tmp_path), reranker=None) == []


# --- Cross-encoder plumbing with a tiny stand-in ONNX model -------------------------
def test_cross_encoder_runs_pairs_through_onnx(tmp_path):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "rir": 4, "failure": 5, "growth": 6, "swim": 7}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    tok.save(str(tmp_path / "tokenizer.json"))

    # logit = (count of token "rir" in the passage segment) - 0.5
    ii = helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["b", "s"])
    am = helper.make_tensor_value_info("attention_mask", TensorProto.INT64, ["b", "s"])
    tt = helper.make_tensor_value_info("token_type_ids", TensorProto.INT64, ["b", "s"])
    out = helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["b", 1])
    nodes = [
        helper.make_node("Constant", [], ["k"], value=helper.make_tensor("k", TensorProto.INT64, [], [4])),
        helper.make_node("Equal", ["input_ids", "k"], ["eq"]),
        helper.make_node("Cast", ["eq"], ["eqf"], to=TensorProto.FLOAT),
        helper.make_node("Cast", ["token_type_ids"], ["ttf"], to=TensorProto.FLOAT),
        helper.make_node("Cast", ["attention_mask"], ["amf"], to=TensorProto.FLOAT),
        helper.make_node("Mul", ["eqf", "ttf"], ["m1"]),
        helper.make_node("Mul", ["m1", "amf"], ["m2"]),
        helper.make_node("Constant", [], ["ax"], value=helper.make_tensor("ax", TensorProto.INT64, [1], [1])),
        helper.make_node("ReduceSum", ["m2", "ax"], ["s"], keepdims=1),
        helper.make_node("Constant", [], ["h"], value=helper.make_tensor("h", TensorProto.FLOAT, [], [0.5])),
        helper.make_node("Sub", ["s", "h"], ["logits"]),
    ]
    model = helper.make_model(helper.make_graph(nodes, "fake_ce", [ii, am, tt], [out]),
                              opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(tmp_path / "model.onnx"))

    ce = search.CrossEncoder(tmp_path)
    scores = ce.score("rir failure", ["growth rir rir", "swim", "rir"], batch=2)
    assert scores[0] > scores[2] > 0.5 > scores[1]   # query's own "rir" (segment A) doesn't count
