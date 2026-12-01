# Lifting Evidence

Two modes over one shared corpus of
open-access resistance-training papers:

1. **Evidence answerer**: ask "is training to failure necessary for growth?" and get a
   synthesis where every claim is cited to a study, plus an evidence strength rating
   (Strong / Moderate / Limited / Insufficient).
2. **Program critic**: paste a program, fill in a table, or upload a CSV/Excel sheet and
   get a review of volume, frequency and progression, grounded in the same studies, with a
   per-section evidence rating.
3. **Show the disagreement**: a toggle on the answerer. When studies conflict, each side is
   shown in its own column with its studies, sample sizes, populations and outcomes, plus
   why the results differ, instead of one blended answer.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...      # never commit this; .env is gitignored

python ingest.py --max 150     # quick first index (~10 min); plain `python ingest.py` pulls up to 600 per source
python refresh.py              # later: pull only papers that are new since the last run
python add_pdf.py paper.pdf    # add your own PDFs (also possible from the app's sidebar)
streamlit run app.py           # UI with both modes
python ask.py "is training to failure necessary for growth?"
python ask.py --program my_program.txt
python ask.py --program examples/program_template.csv   # structured: .csv, .tsv or .xlsx
python ask.py --disagree "does training to failure build more muscle?"
pytest -q tests                # offline tests, no API key needed
```

## Deploy on Streamlit Community Cloud

Streamlit Cloud starts from a fresh checkout and can't run the 10-minute ingestion on every
reboot, so the parsed papers ship in the repo as one compressed snapshot and the app
re-embeds them on first start (a few minutes, once per server boot).

1. On your machine, after `python ingest.py`:
   ```bash
   python -m liftrag.snapshot export          # writes snapshot/papers.jsonl.gz (a few MB)
   git add snapshot/papers.jsonl.gz && git commit -m "Update paper snapshot" && git push
   ```
   Re-run this whenever you re-ingest. The papers are Europe PMC open-access full text;
   their licences (CC BY, BY-NC, BY-ND and similar) allow non-commercial redistribution
   with attribution, which the app's source links provide.
2. At [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, click
   **Create app**, pick this repo, branch `main`, main file `app.py`. Under
   **Advanced settings**, choose Python 3.12 and paste your secrets
   (see `.streamlit/secrets.toml.example`):
   ```toml
   ANTHROPIC_API_KEY = "sk-ant-..."
   APP_PASSWORD = "..."          # optional; remove to make the app open to anyone
   DAILY_REQUEST_LIMIT = 100     # optional; app-wide answers per day
   ```
3. Deploy. The first visit builds the index; later visits are instant until the next reboot.

Cost guard: every answer is a paid Opus call on your key. When hosted, the app caps answers
per day across all visitors (default 100, `DAILY_REQUEST_LIMIT`), and `APP_PASSWORD` keeps
strangers out. Also set a monthly spend limit for the key in the Anthropic Console.
Locally, with no secrets file, neither guard applies.

## How it works

```
Europe PMC search (open access, full text, 2005+)         SportRxiv preprints (OAI-PMH feed)   your own PDFs
  -> JATS XML parsed into sections                         -> kept if about resistance training  -> PDF text split
     (references, funding etc. dropped; captions kept)     -> galley PDF parsed into sections       into sections
  -> study design from PubMed publication types, keywords only as fallback
     (meta-analysis > systematic review > RCT > ...)
  -> ~1,400-char chunks, prefixed with paper title + section, embedded into local Chroma
question / program
  -> hybrid search: BM25 keywords (with RIR/1RM/ROM-style synonyms) + vectors, fused (RRF)
  -> local cross-encoder reranks the top 40, stronger designs weighted up, max 2 chunks per paper
  -> each paper becomes one citable document (Claude citations API)
  -> Claude answers only from those documents; [n] markers map to the source list
```

The program critic makes two calls: a quick structured read of the program
(sets per muscle per week, frequency, progression, plus search queries specific to it),
then the grounded review. Retrieval for it combines those queries with fixed baseline
ones on volume, frequency, progression and proximity to failure.

| File | What it does |
|---|---|
| `liftrag/config.py` | Model, seed queries, chunk and retrieval sizes |
| `liftrag/corpus.py` | Europe PMC search, full-text download, JATS parsing, design classifier |
| `liftrag/sportrxiv.py` | SportRxiv OAI-PMH feed, relevance filter, preprint PDF download |
| `liftrag/pdfs.py` | PDF text to sections (headings, running headers, references dropped); uploads |
| `liftrag/refresh.py` | Pulls every source, indexes only new papers, remembers the last run date |
| `liftrag/index.py` | Chunking and the Chroma collection |
| `liftrag/search.py` | Hybrid keyword + vector search, reranker, design weighting |
| `liftrag/rag.py` | Retrieval entry point, Claude calls, citation rendering, both modes |
| `liftrag/program_input.py` | Structured programs: table parsing, header aliases, weekly sets per muscle from tags |
| `liftrag/disagreement.py` | Disagreement view: sides, sample sizes, quote verification |
| `liftrag/prompts.py` | System prompts and the evidence strength scale |
| `liftrag/snapshot.py` | Export papers to `snapshot/papers.jsonl.gz` and rebuild the index from it |
| `liftrag/deploy.py` | Streamlit secrets, first-boot index build, password and daily cap |
| `app.py` / `ask.py` | Streamlit UI / command line |
| `ingest.py` / `refresh.py` / `add_pdf.py` | First build / incremental update / add your own PDFs |

## Sources

- **Europe PMC**: open-access full text, searched with the seed queries in `config.py`.
- **SportRxiv preprints**: every preprint on the server is listed, and only those matching
  `SPORTRXIV_FILTER` in `config.py` (resistance training, hypertrophy, 1RM, RIR and so on) are kept.
  They are labelled "SportRxiv preprint (not peer reviewed)" as their journal, which Claude and the
  source list both see. Full text comes from the preprint PDF; if that fails, the abstract is used.
- **Your PDFs**: `python add_pdf.py file.pdf [--title ... --authors "Smith J, Lee K" --year 2024 --doi ...]`
  or the sidebar uploader in the app (shown only when running locally, not on the hosted demo). Title, authors and year are guessed when not given. Originals
  are kept in `data/uploads/`. Adding the same file again replaces it. Scanned PDFs have no text layer
  and are skipped.

## Keeping the index current

`python refresh.py` asks each source only for papers that appeared since its last successful
run (stored in `data/refresh_state.json`, with 7 days of overlap), downloads the new ones and
indexes just those. A source that fails keeps its old date and is retried next time; the exit
code is 1 so a scheduler can flag it. `--since 2026-01-01` overrides the saved date. If a run is
interrupted between saving and indexing, `python ingest.py --reindex` catches the index up.

To run it weekly on a Mac, add a cron line (`crontab -e`):

```
0 6 * * 1  cd /path/to/lifting-rag && .venv/bin/python refresh.py >> data/refresh.log 2>&1
```

Cron only fires while the Mac is awake; a launchd agent with `StartCalendarInterval` catches up
after sleep if that matters. The hosted app reads the committed snapshot, so after a refresh run
`python -m liftrag.snapshot export` and commit it to ship the new papers there.

## Structured programs

Columns (see `examples/program_template.csv`): Day, Exercise, Sets, Reps, Effort, Rest,
Muscles, Notes. Common header spellings ("Session", "Movement", "RPE", "Rep range") are
recognised, unknown columns are folded into Notes, a blank Day continues the session above,
and CSVs separated by commas, semicolons or tabs all work. The table is one training week.

If every row has a Muscles tag (`chest, triceps:0.5`), weekly sets and sessions per muscle
are counted in code and replace the model's estimate, so compound lifts are counted the
way you intend. A muscle counts as trained on a day only at a weight of 0.5 or more.

## Disagreement view

Retrieval runs the question plus two phrasings that pull in both null and positive results.
Claude returns a structured report (sides, and per study: design, n, population, duration,
outcome, finding, and a verbatim quote). The citations API can't be combined with
structured output, so every quote is checked against that paper's retrieved passages and
flagged in the UI if it isn't found. Sample sizes come only from the excerpts and show as
"not stated" otherwise. Studies naming a document that wasn't retrieved are dropped.

## First-version guesses (worth tuning)

- **Corpus**: 12 seed queries in `config.py` (failure, volume, frequency, load, ROM,
  rest, periodization, tempo, protein, trained lifters), plus SportRxiv preprints kept by a
  keyword filter.
- **Refresh date field**: Europe PMC is filtered on `FIRST_IDATE` (date first indexed), so
  older papers that only recently became available are still picked up.
- **PDF sections**: found by heading lines ("Methods", "2.1 Participants"). PDFs with unusual
  headings end up as fewer, larger sections, which still chunk and retrieve fine.
- **Embeddings**: Chroma's built-in all-MiniLM-L6-v2. Free and local, but a general
  model; a stronger embedder would probably retrieve better on scientific text.
- **Design classifier**: PubMed publication types (Meta-Analysis, Systematic Review,
  Randomized Controlled Trial, ...) from Europe PMC decide the label. A generic tag
  ("Review", "Clinical Trial") can be upgraded by the title, since PubMed indexing lags.
  Keyword rules are used only when there are no useful tags. Claude is told which source
  the label came from. `ingest.py --reindex` re-applies the classifier to saved papers.
- **Design weight**: reranked relevance (0 to 1) times 1.20 for meta-analyses, 1.15
  systematic reviews, 1.12 RCTs, 1.05 other controlled trials (`search.py`). An
  irrelevant meta-analysis gains almost nothing.
- **Reranker**: `cross-encoder/ms-marco-MiniLM-L6-v2` run locally with onnxruntime,
  downloaded once (~90 MB) to `~/.cache/liftrag`. Set `LIFTRAG_RERANKER=none` to skip it;
  if it can't load, retrieval falls back to the fused ranking.
- **Evidence scale**: defined in `prompts.py`, loosely GRADE-like. Claude assigns it.
- **Model**: `claude-opus-5-5` at effort `high`, with server-side refusal fallback on.
- **No query rewriting** in the answerer yet; the question is searched as is.
