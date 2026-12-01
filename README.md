# Lifting Evidence

Two modes over one shared corpus of
open-access resistance-training papers:

1. **Evidence answerer**: ask "is training to failure necessary for growth?" and get a
   synthesis where every claim is cited to a study, plus an evidence strength rating
   (Strong / Moderate / Limited / Insufficient).
2. **Program critic**: paste a program and get a review of volume, frequency and
   progression, grounded in the same studies, with a per-section evidence rating.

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
pytest -q tests                # offline tests, no API key needed
```

## How it works

```
Europe PMC search (open access, full text, 2005+)         SportRxiv preprints (OAI-PMH feed)   your own PDFs
  -> JATS XML parsed into sections                         -> kept if about resistance training  -> PDF text split
     (references, funding etc. dropped; captions kept)     -> galley PDF parsed into sections       into sections
  -> study design auto-classified (meta-analysis > systematic review > RCT > ...)
  -> ~1,400-char chunks, prefixed with paper title + section, embedded into local Chroma
question / program
  -> retrieve 60 candidates per query, small boost for stronger designs, max 2 chunks per paper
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
| `liftrag/rag.py` | Retrieval, Claude calls, citation rendering, both modes |
| `liftrag/prompts.py` | System prompts and the evidence strength scale |
| `app.py` / `ask.py` | Streamlit UI / command line |
| `ingest.py` / `refresh.py` / `add_pdf.py` | First build / incremental update / add your own PDFs |

## Sources

- **Europe PMC**: open-access full text, searched with the seed queries in `config.py`.
- **SportRxiv preprints**: every preprint on the server is listed, and only those matching
  `SPORTRXIV_FILTER` in `config.py` (resistance training, hypertrophy, 1RM, RIR and so on) are kept.
  They are labelled "SportRxiv preprint (not peer reviewed)" as their journal, which Claude and the
  source list both see. Full text comes from the preprint PDF; if that fails, the abstract is used.
- **Your PDFs**: `python add_pdf.py file.pdf [--title ... --authors "Smith J, Lee K" --year 2024 --doi ...]`
  or the sidebar uploader in the app. Title, authors and year are guessed when not given. Originals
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
after sleep if that matters.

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
- **Design classifier**: keyword rules on title, abstract and publication type. The label
  is shown to Claude as "may be wrong", and Claude is told to trust the excerpt.
- **Design boost**: +0.06 for meta-analyses down to +0.02 for within-subject trials on
  cosine similarity, to break near-ties in favour of stronger evidence.
- **Evidence scale**: defined in `prompts.py`, loosely GRADE-like. Claude assigns it.
- **Model**: `claude-opus-5-5` at effort `high`, with server-side refusal fallback on.
- **No reranker or query rewriting** in the answerer yet; the question is embedded as is.
