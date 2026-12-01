"""Central settings. Everything here is a first-version guess; tune freely."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
PAPERS_DIR = DATA_DIR / "papers"        # one JSON per paper (metadata + parsed sections)
UPLOADS_DIR = DATA_DIR / "uploads"      # original PDFs people added themselves
REFRESH_STATE = DATA_DIR / "refresh_state.json"   # last successful pull date per source
CHROMA_DIR = DATA_DIR / "chroma"        # persistent vector store
COLLECTION = "lifting_papers"

# Claude model for generation. Opus 5.5 is the current default model.
MODEL = "claude-opus-5-5"
# Opus 5.5 defaults to "medium" effort; "high" gives more careful synthesis at more cost.
EFFORT = "high"

# --- Corpus -----------------------------------------------------------------
# Europe PMC mirrors PubMed Central and exposes the open-access full-text XML.
EUROPE_PMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"
MIN_YEAR = 2005
PER_QUERY = 60          # max papers pulled per seed query
MAX_PAPERS = 600        # overall cap for a first index

# GUESS: seed topics an evidence-based lifter actually asks about. Add/remove freely.
_RT = '("resistance training" OR "resistance exercise" OR "strength training" OR "weight training")'
SEED_QUERIES = [
    f'{_RT} AND (hypertrophy OR "muscle thickness" OR "muscle cross-sectional area" OR "lean mass")',
    f'{_RT} AND ("muscular strength" OR "1RM" OR "one-repetition maximum")',
    f'{_RT} AND ("momentary failure" OR "muscle failure" OR "proximity to failure" OR "repetitions in reserve" OR "RIR")',
    f'{_RT} AND ("training volume" OR "number of sets" OR "weekly sets" OR "dose-response")',
    f'{_RT} AND ("training frequency" OR "sessions per week" OR "split routine")',
    f'{_RT} AND (load OR "repetition range" OR "low-load" OR "high-load")',
    f'{_RT} AND ("range of motion" OR "lengthened" OR "partial repetitions" OR "muscle length")',
    f'{_RT} AND ("rest interval" OR "inter-set rest")',
    f'{_RT} AND (periodization OR periodisation OR "progressive overload" OR autoregulation)',
    f'{_RT} AND ("eccentric" OR "tempo" OR "repetition duration")',
    f'{_RT} AND ("protein supplementation" OR "protein intake")',
    f'{_RT} AND ("trained individuals" OR "resistance-trained")',
]

# --- SportRxiv preprints -----------------------------------------------------
# SportRxiv runs on PKP Open Preprint Systems, which exposes a standard OAI-PMH feed.
SPORTRXIV_OAI = "https://sportrxiv.org/index.php/server/oai"
# SportRxiv covers all of sport science, so keep only preprints that look like they are
# about resistance training. GUESS: matched on title + abstract + keywords.
SPORTRXIV_FILTER = (
    r"resistance[- ](training|exercise)|strength[- ]training|weight[- ]?training|"
    r"weightlifting|powerlifting|bodybuilding|hypertroph|\b1 ?RM\b|one[- ]repetition maximum|"
    r"repetitions? in reserve|\bRIR\b|\bRPE\b|proximity to failure|training to failure|"
    r"muscle (growth|thickness|size|cross-sectional)|set volume|lifting"
)
SPORTRXIV_JOURNAL = "SportRxiv preprint (not peer reviewed)"

# --- Refresh -----------------------------------------------------------------
# Each refresh re-checks this many days before the last run, so papers that were
# indexed late upstream are not missed. Already-saved papers are skipped anyway.
REFRESH_OVERLAP_DAYS = 7
REFRESH_PER_QUERY = 100   # new papers per seed query per refresh

# --- Chunking / retrieval ---------------------------------------------------
CHUNK_CHARS = 1400
CHUNK_OVERLAP = 200
CANDIDATES = 60          # pulled from the vector store before reranking
TOP_K = 14               # chunks handed to Claude
MAX_CHUNKS_PER_PAPER = 2
