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

python ingest.py --max 150     # quick first index (~10 min); plain `python ingest.py` pulls up to 600
streamlit run app.py           # UI with both modes
python ask.py "is training to failure necessary for growth?"
python ask.py --program my_program.txt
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
Europe PMC search (open access, full text, 2005+)
  -> JATS XML parsed into sections (references, funding etc. dropped; table captions kept)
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
| `liftrag/index.py` | Chunking and the Chroma collection |
| `liftrag/rag.py` | Retrieval, Claude calls, citation rendering, both modes |
| `liftrag/prompts.py` | System prompts and the evidence strength scale |
| `liftrag/snapshot.py` | Export papers to `snapshot/papers.jsonl.gz` and rebuild the index from it |
| `liftrag/deploy.py` | Streamlit secrets, first-boot index build, password and daily cap |
| `app.py` / `ask.py` | Streamlit UI / command line |

## First-version guesses (worth tuning)

- **Corpus**: 12 seed queries in `config.py` (failure, volume, frequency, load, ROM,
  rest, periodization, tempo, protein, trained lifters). Europe PMC only, so SportRxiv
  preprints are not in yet.
- **Embeddings**: Chroma's built-in all-MiniLM-L6-v2. Free and local, but a general
  model; a stronger embedder would probably retrieve better on scientific text.
- **Design classifier**: keyword rules on title, abstract and publication type. The label
  is shown to Claude as "may be wrong", and Claude is told to trust the excerpt.
- **Design boost**: +0.06 for meta-analyses down to +0.02 for within-subject trials on
  cosine similarity, to break near-ties in favour of stronger evidence.
- **Evidence scale**: defined in `prompts.py`, loosely GRADE-like. Claude assigns it.
- **Model**: `claude-opus-5-5` at effort `high`, with server-side refusal fallback on.
- **No reranker or query rewriting** in the answerer yet; the question is embedded as is.
