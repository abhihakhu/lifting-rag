"""Streamlit UI: `streamlit run app.py`."""
import os

import streamlit as st

import pandas as pd

from liftrag import config, deploy, disagreement, pdfs, program_input, rag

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

if not deploy.is_hosted():
    # Local only: on the shared demo, uploads would land in everyone's index and vanish on reboot.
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
    """Uploaded PDFs without a DOI have no URL; show their title as plain text."""
    return f"[{m.get('title', '')}]({m['url']})" if m.get("url") else m.get("title", "")


LIMIT_MSG = "This demo has reached its daily answer limit. Please try again tomorrow."

def spend_request():
    """Count one model call against the demo's daily limit; stop the page if it's used up."""
    if not deploy.take_request():
        st.error(LIMIT_MSG)
        st.stop()


STRENGTH_COLOR = {"Strong": "green", "Moderate": "blue", "Limited": "orange", "Insufficient": "red"}


def show_sources(sources: list[rag.Source]):
    cited = [s for s in sources if s.cited]
    others = [s for s in sources if not s.cited]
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


def show_strength(strength: str | None):
    if strength:
        c = STRENGTH_COLOR.get(strength, "gray")
        st.markdown(f"#### :{c}-background[Evidence strength: {strength}]")


def show(answer: rag.Answer):
    if answer.evidence_strength:
        c = STRENGTH_COLOR.get(answer.evidence_strength, "gray")
        st.markdown(f"#### :{c}-background[Evidence strength: {answer.evidence_strength}]")
    st.markdown(answer.markdown)
    if answer.extracted:
        with st.expander("How the program was read"):
            st.json(answer.extracted)
    show_sources(answer.sources)


def show_disagreement(d: disagreement.DisagreementAnswer):
    show_strength(d.evidence_strength)
    st.markdown(f"**Bottom line:** {d.bottom_line}")
    if not d.sides:
        return
    if not d.contested:
        st.info("The retrieved studies don't meaningfully disagree on this question, so there is only one side.")
    cols = st.columns(len(d.sides)) if len(d.sides) <= 3 else [st.container() for _ in d.sides]
    for i, (col, side) in enumerate(zip(cols, d.sides)):
        with col:
            st.markdown(f"#### {'ABCD'[i] if i < 4 else i + 1}. {side.position}")
            st.caption(side.n_label())
            st.markdown(side.summary)
            for s in side.studies:
                f = s.finding
                with st.container(border=True):
                    m = s.source.meta
                    st.markdown(f"**[{s.source.n}] {rag.short_cite(m)}**  \n{title_link(m)}")
                    n = f"**n = {f.sample_size}**" if f.sample_size else "**n not stated**"
                    st.markdown(f"{n} · {f.sample_note}  \n{f.design}  \n{f.population} · {f.duration}  \n"
                                f"*Outcome:* {f.outcome}")
                    st.markdown(f.finding)
                    mark = "✓ quote found in the paper's excerpt" if s.quote_verified else "⚠ quote not found in the excerpt; check the source"
                    with st.expander(mark):
                        st.markdown(f"> {f.quote}")
    if any(s.has_pooled for s in d.sides):
        st.caption("Participant totals add up the studies on each side. A meta-analysis's pooled n can overlap "
                   "with trials listed separately, so treat totals as rough.")
    if d.why_they_differ:
        st.markdown("### Why they differ")
        st.markdown("\n".join(f"- {w}" for w in d.why_they_differ))
    if d.what_would_settle_it:
        st.markdown(f"**What would settle it:** {d.what_would_settle_it}")
    if d.dropped:
        with st.expander(f"{len(d.dropped)} entries dropped (named a document that wasn't retrieved)"):
            for x in d.dropped:
                st.markdown(f"- {x}")
    show_sources(d.sources)


ask_tab, critic_tab = st.tabs(["Ask the evidence", "Critique my program"])

with ask_tab:
    q = st.text_input("Question", placeholder="Is training to failure necessary for growth?")
    split = st.toggle("Show the disagreement", help="When studies conflict, show each side with its studies and "
                      "sample sizes instead of one blended answer.")
    if st.button("Answer", type="primary", disabled=not q):
        spend_request()
        if split:
            with st.spinner("Searching studies and sorting them by what they found..."):
                show_disagreement(disagreement.analyze(q))
        else:
            with st.spinner("Searching studies and writing a cited answer..."):
                show(rag.answer_question(q))


def program_details(key: str):
    c1, c2 = st.columns(2)
    goal = c1.selectbox("Goal", program_input.GOALS, key=f"{key}_goal")
    level = c2.selectbox("Training experience", program_input.LEVELS, key=f"{key}_level")
    progression = st.text_input("How do you progress?", key=f"{key}_prog",
                                placeholder="e.g. add reps until the top of the range, then add 2.5 kg")
    notes = st.text_input("Anything else (deloads, injuries, time limits)", key=f"{key}_notes")
    return dict(goal=goal, level=level, progression=progression, other_notes=notes)


def program_table(df: pd.DataFrame, key: str) -> pd.DataFrame:
    return st.data_editor(
        df, key=key, num_rows="dynamic", width="stretch", hide_index=True,
        column_config={c: st.column_config.TextColumn(c, help=h) for c, h in program_input.COLUMN_HELP.items()},
    )


def run_structured(df: pd.DataFrame, details: dict, key: str):
    try:
        sp = program_input.from_dataframe(df, **details)
    except ValueError as e:
        st.error(str(e))
        return
    for w in sp.warnings:
        st.warning(w)
    if sp.fully_tagged:
        with st.expander("Weekly sets per muscle (from your tags)"):
            st.dataframe(pd.DataFrame(sp.muscle_doses()), hide_index=True)
    if st.button("Critique", type="primary", key=f"{key}_go"):
        spend_request()
        with st.spinner("Reading the program, searching studies and writing the review..."):
            show(rag.critique_program(sp))


with critic_tab:
    how = st.radio("How do you want to enter it?", ["Paste text", "Fill in a table", "Upload CSV or Excel"],
                   horizontal=True)
    if how == "Paste text":
        prog = st.text_area("Paste your program", height=260,
                            placeholder="Day 1 Upper: Bench 3x6-8 @RPE8, Row 3x8-10 ...\nDay 2 Lower: ...")
        if st.button("Critique", type="primary", disabled=not prog):
            spend_request()
            with st.spinner("Reading the program, searching studies and writing the review..."):
                show(rag.critique_program(prog))
    elif how == "Fill in a table":
        st.caption("One row per exercise for one training week. Leave Day blank to stay on the same session. "
                   "Fill in Muscles (e.g. `chest, triceps:0.5`) and weekly sets are counted exactly instead of estimated.")
        details = program_details("form")
        edited = program_table(program_input.template_dataframe(), "form_table")
        run_structured(edited, details, "form")
    else:
        st.download_button("Download the template (CSV)", program_input.template_dataframe().to_csv(index=False),
                           file_name="program_template.csv", mime="text/csv")
        up = st.file_uploader("Program spreadsheet", type=["csv", "tsv", "txt", "xlsx", "xls"])
        if up is not None:
            try:
                raw = program_input.read_table(up.getvalue(), up.name)
                df, notes = program_input.normalize_columns(raw)
            except Exception as e:  # noqa: BLE001
                st.error(f"Couldn't read that file: {e}")
            else:
                for n in notes:
                    st.info(n)
                st.caption("Check how the file was read and fix anything below before running the critique.")
                details = program_details("upload")
                edited = program_table(df.fillna(""), f"upload_table_{up.name}")
                run_structured(edited, details, "upload")
