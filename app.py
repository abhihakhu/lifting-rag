"""Streamlit UI: `streamlit run app.py`."""
import os

import streamlit as st

from liftrag import config, deploy, rag

st.set_page_config(page_title="Lifting Evidence", page_icon="🏋️", layout="centered")
st.title("Lifting Evidence")
st.caption("One question or one program in, one answer out, grounded only in indexed open-access studies.")

deploy.load_secrets()
deploy.require_password()
if not os.environ.get("ANTHROPIC_API_KEY"):
    st.warning("No ANTHROPIC_API_KEY found. Export it locally, or add it under the app's Secrets on Streamlit Cloud.")

try:
    n_chunks = deploy.ensure_index()
except Exception as e:  # noqa: BLE001
    n_chunks = 0
    st.error(f"Could not open the index: {e}")
if not n_chunks:
    st.warning("The index is empty. Run `python ingest.py` first, or commit a snapshot (see README).")
else:
    st.caption(f"{n_chunks:,} passages indexed · model `{config.MODEL}`")

LIMIT_MSG = "This demo has reached its daily answer limit. Please try again tomorrow."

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
        st.markdown(f"**[{s.n}]** {rag.short_cite(m)}. [{m['title']}]({m['url']}). *{m['journal']}*. "
                    f"Design: {m['design']}")
        with st.expander("Retrieved passages"):
            for p in s.passages:
                st.text(p)
    if others:
        with st.expander(f"{len(others)} retrieved but not cited"):
            for s in others:
                st.markdown(f"[{s.n}] {rag.short_cite(s.meta)}. [{s.meta['title']}]({s.meta['url']})")


ask_tab, critic_tab = st.tabs(["Ask the evidence", "Critique my program"])

with ask_tab:
    q = st.text_input("Question", placeholder="Is training to failure necessary for growth?")
    if st.button("Answer", type="primary", disabled=not q):
        if not deploy.take_request():
            st.error(LIMIT_MSG)
            st.stop()
        with st.spinner("Searching studies and writing a cited answer..."):
            show(rag.answer_question(q))

with critic_tab:
    prog = st.text_area("Paste your program", height=260,
                        placeholder="Day 1 Upper: Bench 3x6-8 @RPE8, Row 3x8-10 ...\nDay 2 Lower: ...")
    if st.button("Critique", type="primary", disabled=not prog):
        if not deploy.take_request():
            st.error(LIMIT_MSG)
            st.stop()
        with st.spinner("Reading the program, searching studies and writing the review..."):
            show(rag.critique_program(prog))
