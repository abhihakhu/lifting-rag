"""Chunk parsed papers and store them in a local Chroma collection."""
from __future__ import annotations

import re

import chromadb
from chromadb.utils import embedding_functions

from . import config
from .corpus import Paper


def embedding_fn():
    # GUESS: Chroma's built-in all-MiniLM-L6-v2 (ONNX, runs locally, no key needed).
    # A science-tuned or larger embedder would likely retrieve better; swap here.
    return embedding_functions.DefaultEmbeddingFunction()


def get_collection(path=None):
    client = chromadb.PersistentClient(path=str(path or config.CHROMA_DIR))
    return client.get_or_create_collection(
        config.COLLECTION, embedding_function=embedding_fn(), metadata={"hnsw:space": "cosine"}
    )


def split_text(text: str, size: int = config.CHUNK_CHARS, overlap: int = config.CHUNK_OVERLAP) -> list[str]:
    """Greedy paragraph-then-sentence packing into ~size-char chunks with overlap."""
    units: list[str] = []
    for para in re.split(r"\n{2,}", text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= size:
            units.append(para)
        else:
            units.extend(s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z(])", para) if s.strip())
    chunks, cur = [], ""
    for u in units:
        if cur and len(cur) + len(u) + 1 > size:
            chunks.append(cur)
            tail = cur[-overlap:]
            cut = tail.find(" ")
            cur = (tail[cut + 1:] if cut >= 0 else tail) + " " + u
        else:
            cur = f"{cur}\n\n{u}" if cur else u
        while len(cur) > size * 1.6:          # pathological very long sentence
            chunks.append(cur[:size])
            cur = cur[size - overlap:]
    if cur:
        chunks.append(cur)
    return chunks


def paper_chunks(p: Paper) -> list[tuple[str, str, dict]]:
    """(id, text, metadata) for every chunk of a paper. Abstract is its own chunk."""
    base = {
        "pmcid": p.pmcid, "title": p.title[:500], "authors": p.authors[:500],
        "year": p.year or 0, "journal": p.journal[:200], "doi": p.doi,
        "design": p.design, "design_rank": p.design_rank, "design_basis": p.design_basis,
        "url": p.url, "source": p.source,
    }
    out = []
    pieces = []
    if p.abstract:
        pieces.append(("Abstract", p.abstract))
    pieces.extend((s["title"], s["text"]) for s in p.sections)
    n = 0
    for sec_title, text in pieces:
        for chunk in split_text(text):
            meta = dict(base, section=sec_title[:200])
            # Prefix the title/section so the embedding knows what the chunk is about.
            embed_text = f"{p.title}\nSection: {sec_title}\n\n{chunk}"
            out.append((f"{p.pmcid}-{n}", embed_text, meta))
            n += 1
    return out


def index_papers(papers: list[Paper], collection=None, batch: int = 128) -> int:
    col = collection or get_collection()
    rows = [c for p in papers for c in paper_chunks(p)]
    for i in range(0, len(rows), batch):
        part = rows[i:i + batch]
        col.upsert(ids=[r[0] for r in part], documents=[r[1] for r in part], metadatas=[r[2] for r in part])
    return len(rows)
