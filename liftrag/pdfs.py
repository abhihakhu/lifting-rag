"""Turn a PDF (an uploaded paper or a SportRxiv preprint) into a Paper.

PDF text has no structure, so sections are found by heading lines such as
"Methods" or "2.1 Participants". Everything after "References" is dropped until the next
recognised heading, and lines repeated on most pages (running headers, footers) are removed.
"""
from __future__ import annotations

import hashlib
import io
import re
from collections import Counter

from pypdf import PdfReader

from . import config
from .corpus import Paper, classify_design_detailed

_HEADINGS = (
    r"abstract|summary|introduction|background|methods?|materials and methods|methodology|"
    r"participants|subjects|study design|procedures?|statistical analys[ie]s|results|"
    r"discussion|limitations|practical applications|conclusions?|"
    r"references|bibliography|acknowledge?ments?|funding|conflicts? of interest|"
    r"competing interests|author contributions?|data availability|supplementary material"
)
HEADING = re.compile(rf"^(?:\d+(?:\.\d+)*\.?\s+)?({_HEADINGS})\s*:?$", re.I)
SKIP = re.compile(
    r"^(references|bibliography|acknowledg|funding|conflicts? of|competing|author contrib|"
    r"data availability|supplementary)", re.I)


def read_pdf(data: bytes) -> tuple[list[str], dict]:
    """Page texts and the document info dictionary."""
    reader = PdfReader(io.BytesIO(data))
    pages = [(p.extract_text() or "") for p in reader.pages]
    info = {}
    try:
        meta = reader.metadata or {}
        info = {"title": (meta.get("/Title") or "").strip(), "author": (meta.get("/Author") or "").strip()}
    except Exception:  # noqa: BLE001 - broken info dicts are common and harmless
        pass
    return pages, info


def _strip_running_lines(pages: list[str]) -> list[list[str]]:
    """Split pages into lines and drop page numbers and lines repeated on most pages."""
    split = [[ln.strip() for ln in p.splitlines()] for p in pages]
    counts = Counter(ln for lines in split for ln in set(lines) if ln)
    min_repeats = max(3, (len(pages) + 1) // 2)
    out = []
    for lines in split:
        out.append([ln for ln in lines if ln and not re.fullmatch(r"\d{1,3}|page \d+( of \d+)?", ln, re.I)
                    and counts[ln] < min_repeats])
    return out


def _join(lines: list[str]) -> str:
    """Join wrapped lines into paragraphs, re-joining words hyphenated across lines."""
    text = ""
    for ln in lines:
        if not text:
            text = ln
        elif text.endswith("-") and ln[:1].islower():
            text = text[:-1] + ln
        else:
            text += " " + ln
    return re.sub(r"\s+", " ", text).strip()


def parse_pdf_text(pages: list[str]) -> tuple[str, list[dict], str]:
    """(abstract, sections, front_matter) from page texts.

    front_matter is the text before the first heading (title, authors, affiliations).
    """
    lines = [ln for page in _strip_running_lines(pages) for ln in page]
    blocks: list[tuple[str | None, list[str]]] = [(None, [])]
    for ln in lines:
        m = HEADING.match(ln) if len(ln) < 60 else None
        if m:
            blocks.append((m.group(1).strip().capitalize(), []))
        else:
            blocks[-1][1].append(ln)

    front = _join(blocks[0][1])
    abstract, sections = "", []
    if len(blocks) == 1:  # no headings found: keep the whole text as one section
        text = front
        return "", ([{"title": "Full text", "text": text}] if len(text) > 40 else []), ""
    for title, body in blocks[1:]:
        if SKIP.match(title):
            continue
        text = _join(body)
        if len(text) <= 40:
            continue
        if title.lower() in ("abstract", "summary") and not abstract:
            abstract = text
        else:
            sections.append({"title": title, "text": text})
    return abstract, sections, front


def _guess_title(info_title: str, front: str, fallback: str) -> str:
    t = info_title
    if t and 15 <= len(t) <= 300 and not re.match(r"(microsoft word|untitled|\S+\.(docx?|pdf|tex))", t, re.I):
        return t
    # First sentence-ish run of the front matter is usually the title.
    m = re.match(r"(.{15,250}?)(?:\s{2,}|\s[A-Z][a-z]+ [A-Z]\.?[a-z]*[,\d*]|$)", front)
    if m and not re.match(r"(preprint|sportrxiv|this is a preprint)", m.group(1), re.I):
        return m.group(1).strip()
    return fallback


def paper_id_for(data: bytes) -> str:
    return "PDF-" + hashlib.sha1(data).hexdigest()[:12]


def pdf_to_paper(data: bytes, *, paper_id: str | None = None, title: str = "", authors: str = "",
                 year: int | None = None, journal: str = "", doi: str = "", abstract: str = "",
                 link: str = "", source: str = "Uploaded PDF", filename: str = "") -> Paper:
    """Build a Paper from PDF bytes. Any metadata given wins over what is guessed from the PDF."""
    pages, info = read_pdf(data)
    pdf_abstract, sections, front = parse_pdf_text(pages)
    title = title or _guess_title(info.get("title", ""), front, filename.rsplit(".", 1)[0] or "Untitled PDF")
    abstract = abstract or pdf_abstract
    if not year:
        m = re.search(r"\b(20[0-3]\d|19[89]\d)\b", front)
        year = int(m.group(1)) if m else None
    paper = Paper(
        pmcid=paper_id or paper_id_for(data),
        title=re.sub(r"\s+", " ", title).strip(),
        authors=authors or info.get("author", ""),
        year=year,
        journal=journal or source,
        doi=doi,
        pub_types=[],
        abstract=abstract,
        sections=sections,
        source=source,
        link=link,
    )
    lead = abstract or " ".join(s["text"] for s in sections[:2])
    paper.design, paper.design_rank, paper.design_basis = classify_design_detailed(paper.title, lead, [])
    return paper


def add_pdf(data: bytes, filename: str = "", index_now: bool = True, collection=None, **meta) -> Paper:
    """Save an uploaded PDF and its parsed paper, then index it. Re-adding the same file replaces it."""
    from . import corpus, index  # local import keeps this module light for tests

    paper = pdf_to_paper(data, filename=filename, **meta)
    if not (paper.abstract or paper.sections):
        raise ValueError("No text could be extracted from this PDF (it may be a scanned image).")
    config.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    (config.UPLOADS_DIR / f"{paper.pmcid}.pdf").write_bytes(data)
    corpus.save(paper)
    if index_now:
        col = collection or index.get_collection()
        col.delete(where={"pmcid": paper.pmcid})   # drop chunks from an earlier version
        index.index_papers([paper], col)
    return paper
