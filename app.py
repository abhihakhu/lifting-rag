"""Streamlit UI: `streamlit run app.py`."""
import streamlit as st

from liftrag import config, pdfs, rag
from liftrag.index import get_collection

st.set_page_config(page_title="Lifting Evidence", page_icon="🏋️", layout="centered")
st.title("Lifting Evidence")
st.caption("One question or one program in, one answer out, grounded only in indexed open-access studies.")

try:
    n_chunks = get_collection().count()
except Exception as e:  # noqa: BLE001
    n_chunks = 0
    st.error(f"Could not open the index: {e}")
if not n_chunks:
    st.warning("The index is empty. Run `python ingest.py` first.")
else:
    st.caption(f"{n_chunks:,} passages indexed · model `{config.MODEL}`")

with st.sidebar:
    st.subheader("Add your own papers")
    st.caption("PDFs you add are parsed, auto-classified by study design and searched like any other paper. "
               "Scanned PDFs without a text layer can't be read.")
    uploads = st.file_uploader("PDF files", type="pdf", accept_multiple_files=True)
    if uploads and st.button("Add to index"):
        for f in uploads:
            try:
                p = pdfs.add_pdf(f.getvalue(), filename=f.name)
                st.success(f"Added: {p.title[:80]} ({p.design}, {p.short_cite})")
            except Exception as e:  # noqa: BLE001
                st.error(f"{f.name}: {e}")
    st.caption("To keep the index current, run `python refresh.py` (see README for scheduling).")


def title_link(m: dict) -> str:
    return f"[{m['title']}]({m['url']})" if m.get("url") else m["title"]


STRENGTH_COLOR = {"Strong": "green", "Moderate": "blue", "Limited": "orange", "Insufficient": "red"}


def show(answer: rag.Answer):
    if answer.evidence_strength:
        c = STRENGTH_COLOR.get(answer.evidence_strength, "gray")
        st.markdown(f"#### :{c}-background[Evidence strength: {answer.evidence_strength}]")
    st.markdown(answer.markdown)
    if answer.extracted:
        with st.expander("How the program was read"):
            st.json(answer.extracted)
    cited = [s for s in answer.sources if s.cited]
    others = [s for s in answer.sources if not s.cited]
    st.subheader("Sources")
    for s in cited:
        m = s.meta
        st.markdown(f"**[{s.n}]** {rag.short_cite(m)}. {title_link(m)}. *{m['journal']}*. "
                    f"Design: {m['design']}")
        with st.expander("Retrieved passages"):
            for p in s.passages:
                st.text(p)
    if others:
        with st.expander(f"{len(others)} retrieved but not cited"):
            for s in others:
                st.markdown(f"[{s.n}] {rag.short_cite(s.meta)}. {title_link(s.meta)}")


ask_tab, critic_tab = st.tabs(["Ask the evidence", "Critique my program"])

with ask_tab:
    q = st.text_input("Question", placeholder="Is training to failure necessary for growth?")
    if st.button("Answer", type="primary", disabled=not q):
        with st.spinner("Searching studies and writing a cited answer..."):
            show(rag.answer_question(q))

with critic_tab:
    prog = st.text_area("Paste your program", height=260,
                        placeholder="Day 1 Upper: Bench 3x6-8 @RPE8, Row 3x8-10 ...\nDay 2 Lower: ...")
    if st.button("Critique", type="primary", disabled=not prog):
        with st.spinner("Reading the program, searching studies and writing the review..."):
            show(rag.critique_program(prog))
