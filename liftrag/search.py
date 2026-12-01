"""Hybrid retrieval: BM25 keyword search + vector search, fused with reciprocal rank
fusion, then reranked with a local cross-encoder and weighted by study design.

Why: embeddings blur exact terms ("RIR", "1RM", "sets per week") that lifters search
for, and keyword search misses paraphrases. Fusing both and letting a cross-encoder read
each (question, passage) pair fixes most of the misses of either alone.

Settings are module constants here rather than in config.py; tune freely.
"""
from __future__ import annotations

import math
import os
import re
import sys
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from . import config

# --- Settings -----------------------------------------------------------------
RRF_K = 60                # standard reciprocal-rank-fusion constant
KEYWORD_CANDIDATES = config.CANDIDATES
RERANK_POOL = 40          # fused candidates per query that the reranker reads
# GUESS: multiplicative boost on 0..1 relevance. Large enough that a relevant
# meta-analysis outranks an equally relevant single trial; an irrelevant meta-analysis
# (relevance near 0) gains almost nothing.
DESIGN_WEIGHT = {1: 0.20, 2: 0.15, 3: 0.12, 4: 0.05}
# "cross-encoder" (default, local ONNX model, ~90 MB download on first use) or "none".
RERANKER = os.environ.get("LIFTRAG_RERANKER", "cross-encoder")
CROSS_ENCODER_REPO = "cross-encoder/ms-marco-MiniLM-L6-v2"
MODEL_DIR = Path(os.environ.get("LIFTRAG_MODEL_DIR", Path.home() / ".cache" / "liftrag" / "ms-marco-MiniLM-L6-v2"))


@dataclass
class Scored:
    id: str
    text: str
    meta: dict
    score: float          # final score: relevance x design weight
    relevance: float      # 0..1 from the reranker (or normalized fused rank)


# --- Tokenizing ---------------------------------------------------------------
_STOP = set("""a an and are as at be by for from has have how i in is it its of on or
that the their this to was were what when which who will with do does should can my
me per vs versus than more less much many any""".split())

# Abbreviations lifters type, paired with how papers spell them out. Either side found
# in the query adds the other side to the keyword query.
SYNONYMS = [
    ("rir", "repetitions in reserve"),
    ("rpe", "rating of perceived exertion"),
    ("1rm", "one repetition maximum"),
    ("rom", "range of motion"),
    ("csa", "cross-sectional area"),
    ("mps", "muscle protein synthesis"),
    ("bfr", "blood flow restriction"),
    ("ffm", "fat-free mass"),
    ("hypertrophy", "muscle growth"),
    ("sets per week", "weekly sets"),
    ("to failure", "momentary failure"),
]


def _stem(t: str) -> str:
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 3 and t.endswith("s") and not t.endswith(("ss", "us", "is")):
        return t[:-1]
    return t


def tokenize(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"\b(\d+)[-\s]?(rm|repetition maximum)\b", r"\1rm", text)   # 1-RM, 1 RM -> 1rm
    return [_stem(t) for t in re.findall(r"[a-z0-9]+", text) if t not in _STOP and len(t) > 1]


def expand_query(q: str) -> str:
    low = f" {q.lower()} "
    extra = []
    for short, long in SYNONYMS:
        if re.search(rf"\b{re.escape(short)}\b", low) and long not in low:
            extra.append(long)
        elif long in low and not re.search(rf"\b{re.escape(short)}\b", low):
            extra.append(short)
    return " ".join([q, *extra])


# --- BM25 ---------------------------------------------------------------------
class BM25:
    def __init__(self, ids: list[str], docs: list[str], metas: list[dict], k1: float = 1.2, b: float = 0.75):
        self.ids, self.docs, self.metas = ids, docs, metas
        self.k1, self.b = k1, b
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.lens = []
        for i, d in enumerate(docs):
            tf = Counter(tokenize(d))
            self.lens.append(sum(tf.values()))
            for term, n in tf.items():
                self.postings[term].append((i, n))
        self.avg = (sum(self.lens) / len(self.lens)) if self.lens else 0.0
        n_docs = len(docs)
        self.idf = {t: math.log(1 + (n_docs - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}

    def search(self, query: str, n: int) -> list[int]:
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, tf in self.postings[term]:
                norm = tf + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg)
                scores[i] += idf * tf * (self.k1 + 1) / norm
        return [i for i, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:n]]


_bm25_cache: dict[tuple, BM25] = {}


def keyword_index(collection) -> BM25:
    """BM25 over every chunk in the collection, built once per process and rebuilt when
    the collection's size changes (a few seconds for ~25k chunks)."""
    key = (str(collection.id), collection.count())
    if key not in _bm25_cache:
        ids, docs, metas = [], [], []
        page = 5000
        for offset in range(0, key[1], page):
            got = collection.get(include=["documents", "metadatas"], limit=page, offset=offset)
            ids += got["ids"]
            docs += got["documents"]
            metas += got["metadatas"]
        _bm25_cache.clear()
        _bm25_cache[key] = BM25(ids, docs, metas)
    return _bm25_cache[key]


# --- Rerankers ----------------------------------------------------------------
class CrossEncoder:
    """ms-marco MiniLM cross-encoder run with onnxruntime + tokenizers (both already
    installed with chromadb). Reads the question and passage together, so it judges
    whether the passage answers the question, not just whether it shares a topic."""

    FILES = {"model.onnx": "onnx/model.onnx", "tokenizer.json": "tokenizer.json"}

    def __init__(self, model_dir: Path = MODEL_DIR):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self._download(model_dir)
        self.tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tok.enable_truncation(max_length=512)
        self.tok.enable_padding()
        self.sess = ort.InferenceSession(str(model_dir / "model.onnx"), providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}

    @classmethod
    def _download(cls, model_dir: Path) -> None:
        model_dir.mkdir(parents=True, exist_ok=True)
        for name, remote in cls.FILES.items():
            dest = model_dir / name
            if dest.exists() and dest.stat().st_size > 0:
                continue
            url = f"https://huggingface.co/{CROSS_ENCODER_REPO}/resolve/main/{remote}"
            print(f"Downloading reranker file {url}", file=sys.stderr)
            tmp = dest.with_suffix(dest.suffix + ".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.rename(dest)

    def score(self, query: str, passages: list[str], batch: int = 16) -> list[float]:
        import numpy as np

        out: list[float] = []
        for i in range(0, len(passages), batch):
            enc = self.tok.encode_batch([(query, p) for p in passages[i:i + batch]])
            feed = {
                "input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
                "token_type_ids": np.array([e.type_ids for e in enc], dtype=np.int64),
            }
            logits = self.sess.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0]
            out.extend(1 / (1 + math.exp(-float(x))) for x in np.asarray(logits).reshape(-1))
        return out


_reranker = None
_reranker_failed = False


def get_reranker():
    """The configured reranker, or None (fused rank order is used instead). A reranker
    that can't load (no network on first run, say) is reported once, not fatal."""
    global _reranker, _reranker_failed
    if RERANKER == "none" or _reranker_failed:
        return None
    if _reranker is None:
        try:
            _reranker = CrossEncoder()
        except Exception as e:  # noqa: BLE001 - any load failure falls back to fused ranking
            _reranker_failed = True
            print(f"Reranker unavailable ({e}); using hybrid ranking without reranking.", file=sys.stderr)
            return None
    return _reranker


# --- Hybrid search ------------------------------------------------------------
def rrf(rankings: list[list[str]], k: int = RRF_K) -> dict[str, float]:
    fused: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for pos, item in enumerate(ranking):
            fused[item] += 1 / (k + pos + 1)
    return fused


def design_weight(meta: dict) -> float:
    return 1 + DESIGN_WEIGHT.get(int(meta.get("design_rank", 9) or 9), 0)


def hybrid_search(queries: list[str], collection, reranker="default") -> list[Scored]:
    """Score candidates for each query; a chunk keeps its best score over all queries.
    Returned best first, without the per-paper cap (the caller applies that)."""
    kw = keyword_index(collection)
    if not kw.ids:
        return []
    if reranker == "default":
        reranker = get_reranker()
    pos = {cid: i for i, cid in enumerate(kw.ids)}
    vec = collection.query(query_texts=queries, n_results=min(config.CANDIDATES, len(kw.ids)), include=[])

    best: dict[str, Scored] = {}
    for q, vec_ids in zip(queries, vec["ids"]):
        kw_ids = [kw.ids[i] for i in kw.search(expand_query(q), KEYWORD_CANDIDATES)]
        fused = rrf([vec_ids, kw_ids])
        pool = [cid for cid, _ in sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:RERANK_POOL]]
        pool = [cid for cid in pool if cid in pos]
        if not pool:
            continue
        if reranker is not None:
            rel = reranker.score(q, [kw.docs[pos[c]] for c in pool])
        else:
            top = max(fused[c] for c in pool)
            rel = [fused[c] / top for c in pool]
        for cid, r in zip(pool, rel):
            meta = kw.metas[pos[cid]]
            s = Scored(cid, kw.docs[pos[cid]], meta, r * design_weight(meta), r)
            if cid not in best or s.score > best[cid].score:
                best[cid] = s
    return sorted(best.values(), key=lambda s: s.score, reverse=True)
