"""Fetch open-access papers from Europe PMC and parse their JATS full text."""
from __future__ import annotations

import copy
import json
import re
import time
from dataclasses import asdict, dataclass, field

import requests
from lxml import etree

from . import config

SKIP_SECTION_TITLES = re.compile(
    r"^(references?|acknowledg|funding|conflicts? of interest|competing interests|"
    r"author contributions?|data availability|supplementary|abbreviations|ethics)",
    re.I,
)


@dataclass
class Paper:
    # `pmcid` is the paper's id across the app. Europe PMC papers use their PMCID;
    # SportRxiv preprints use "SRXIV-<n>" and uploaded PDFs "PDF-<hash>".
    pmcid: str
    title: str
    authors: str
    year: int | None
    journal: str
    doi: str
    pub_types: list[str]
    abstract: str
    design: str = "Unclassified"          # filled by classify_design
    design_rank: int = 7
    design_basis: str = ""                # where the design label came from
    sections: list[dict] = field(default_factory=list)   # [{"title": str, "text": str}]
    source: str = "Europe PMC"            # "Europe PMC" | "SportRxiv" | "Uploaded PDF"
    link: str = ""                        # landing page when it is not a PMC article

    @property
    def url(self) -> str:
        if self.link:
            return self.link
        if self.pmcid.startswith("PMC"):
            return f"https://pmc.ncbi.nlm.nih.gov/articles/{self.pmcid}/"
        return f"https://doi.org/{self.doi}" if self.doi else ""

    @property
    def short_cite(self) -> str:
        first = (self.authors.split(",")[0] or "Unknown").strip()
        etal = " et al." if "," in self.authors else ""
        return f"{first}{etal} ({self.year or 'n.d.'})"


# --- Study design ------------------------------------------------------------
# Rank 1 = strongest design for causal questions. Rank 7 = unknown.
DESIGN_LABELS = {
    1: "Meta-analysis",
    2: "Systematic review",
    3: "Randomized controlled trial",
    4: "Controlled / within-subject trial",
    5: "Observational study",
    6: "Narrative review / position stand",
    7: "Unclassified",
}

# PubMed publication types (as Europe PMC returns them in pubTypeList), plus the JATS
# article-type values Europe PMC uses for PMC-only records. Lower-cased keys.
PUBTYPE_RANKS = {
    "meta-analysis": 1,
    "network meta-analysis": 1,
    "systematic review": 2,
    "systematic-review": 2,
    "randomized controlled trial": 3,
    "randomized controlled trial, veterinary": 3,
    "equivalence trial": 3,
    "pragmatic clinical trial": 3,
    "adaptive clinical trial": 3,
    "controlled clinical trial": 4,
    "clinical trial": 4,
    "clinical trial, phase i": 4,
    "clinical trial, phase ii": 4,
    "clinical trial, phase iii": 4,
    "clinical trial, phase iv": 4,
    "observational study": 5,
    "twin study": 5,
    "review": 6,
    "review-article": 6,
    "scoping review": 6,
    "practice guideline": 6,
    "guideline": 6,
    "consensus development conference": 6,
    "editorial": 6,
    "comment": 6,
    "letter": 6,
}
# Tags that only say "some kind of review" or "some kind of trial". PubMed indexing lags
# (new papers carry no design tags for months, and "Systematic Review" only exists since
# 2019), so for these we let the title upgrade the design.
GENERIC_TAG_RANKS = {4, 6}

# Keyword fallback on title and abstract, used when the tags say nothing specific.
DESIGN_RULES = [
    (1, r"meta-?analy|meta-regression"),
    (2, r"systematic review|umbrella review"),
    (3, r"randomi[sz]ed|random allocation|randomly (assigned|allocated)"),
    (4, r"within-subject|crossover|cross-over|unilateral|contralateral|controlled trial"),
    (5, r"cross-sectional|cohort|observational|case-control|retrospective"),
    (6, r"\breview\b|position stand|consensus|commentary|perspective"),
]


def _keyword_rank(text: str, allowed: set[int] | None = None) -> int | None:
    text = text.lower()
    for rank, pat in DESIGN_RULES:
        if allowed is not None and rank not in allowed:
            continue
        if re.search(pat, text):
            return rank
    return None


def _tag_rank(pub_types: list[str]) -> int | None:
    ranks = [PUBTYPE_RANKS[t.strip().lower()] for t in pub_types if t.strip().lower() in PUBTYPE_RANKS]
    return min(ranks) if ranks else None


def classify_design_detailed(title: str, abstract: str, pub_types: list[str]) -> tuple[str, int, str]:
    """(label, rank, basis). basis says where the label came from, so the answer can say
    how much to trust it: 'PubMed publication type', 'PubMed type + title' or 'keyword guess'."""
    tag = _tag_rank(pub_types)
    if tag is not None and tag not in GENERIC_TAG_RANKS:
        # A specific design tag wins over keywords, except that a title naming a stronger
        # design of the same family (an SR whose title says meta-analysis) upgrades it.
        kw = _keyword_rank(title, allowed={1}) if tag == 2 else None
        if kw is not None:
            return DESIGN_LABELS[kw], kw, "PubMed type + title"
        return DESIGN_LABELS[tag], tag, "PubMed publication type"
    if tag == 6:
        # "Review": only a title that says meta-analysis / systematic review can upgrade it.
        kw = _keyword_rank(title, allowed={1, 2})
        if kw is not None:
            return DESIGN_LABELS[kw], kw, "PubMed type + title"
        return DESIGN_LABELS[6], 6, "PubMed publication type"
    if tag == 4:
        # "Clinical Trial": the text may say it was randomized, nothing stronger.
        kw = _keyword_rank(f"{title} {abstract[:1500]}", allowed={3})
        if kw is not None:
            return DESIGN_LABELS[kw], kw, "PubMed type + title"
        return DESIGN_LABELS[4], 4, "PubMed publication type"
    # No useful tags: keyword guess, title first since it is the most reliable signal.
    kw = _keyword_rank(title)
    if kw is None:
        kw = _keyword_rank(abstract[:1500])
    if kw is None:
        return DESIGN_LABELS[7], 7, "unknown"
    return DESIGN_LABELS[kw], kw, "keyword guess"


def classify_design(title: str, abstract: str, pub_types: list[str]) -> tuple[str, int]:
    label, rank, _ = classify_design_detailed(title, abstract, pub_types)
    return label, rank


def reclassify(paper: "Paper") -> "Paper":
    paper.design, paper.design_rank, paper.design_basis = classify_design_detailed(
        paper.title, paper.abstract, paper.pub_types)
    return paper


# --- Europe PMC --------------------------------------------------------------
def _get(url: str, params: dict | None = None, tries: int = 4) -> requests.Response:
    for i in range(tries):
        try:
            r = requests.get(url, params=params, timeout=30)
            if r.status_code == 200:
                return r
            if r.status_code in (404, 400):
                r.raise_for_status()
        except requests.RequestException:
            if i == tries - 1:
                raise
        time.sleep(1.5 * (i + 1))
    r.raise_for_status()
    return r


def search(query: str, limit: int, since: str | None = None) -> list[dict]:
    """Return Europe PMC 'core' records for open-access, full-text papers.

    `since` (YYYY-MM-DD) keeps only records first indexed by Europe PMC on or after that date.
    """
    q = f"({query}) AND OPEN_ACCESS:y AND HAS_FT:y AND PUB_YEAR:[{config.MIN_YEAR} TO 3000] AND SRC:PMC"
    if since:
        q += f" AND FIRST_IDATE:[{since} TO 3000-12-31]"
    out, cursor = [], "*"
    while len(out) < limit:
        r = _get(
            f"{config.EUROPE_PMC}/search",
            {"query": q, "format": "json", "resultType": "core",
             "pageSize": min(100, limit - len(out)), "cursorMark": cursor},
        )
        data = r.json()
        hits = data.get("resultList", {}).get("result", [])
        if not hits:
            break
        out.extend(h for h in hits if h.get("pmcid"))
        nxt = data.get("nextCursorMark")
        if not nxt or nxt == cursor:
            break
        cursor = nxt
    return out[:limit]


def record_to_paper(rec: dict) -> Paper:
    pub_types = rec.get("pubTypeList", {}).get("pubType", []) or []
    title = _clean(rec.get("title", ""))
    abstract = _clean(re.sub(r"<[^>]+>", " ", rec.get("abstractText", "") or ""))
    year = rec.get("pubYear")
    paper = Paper(
        pmcid=rec["pmcid"],
        title=title,
        authors=rec.get("authorString", "") or "",
        year=int(year) if year and str(year).isdigit() else None,
        journal=(rec.get("journalInfo", {}) or {}).get("journal", {}).get("title", "")
        or rec.get("journalTitle", ""),
        doi=rec.get("doi", "") or "",
        pub_types=pub_types,
        abstract=abstract,
    )
    return reclassify(paper)


def fetch_fulltext(pmcid: str) -> bytes | None:
    try:
        return _get(f"{config.EUROPE_PMC}/{pmcid}/fullTextXML").content
    except requests.HTTPError:
        return None


# --- JATS parsing ------------------------------------------------------------
def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def _text(el) -> str:
    """Paragraph text without reference markers ([12]) or embedded tables/figures."""
    el = copy.deepcopy(el)
    for x in el.xpath(".//table-wrap|.//fig|.//disp-formula"):
        parent = x.getparent()
        prev = x.getprevious()
        tail = x.tail or ""
        if prev is not None:
            prev.tail = (prev.tail or "") + tail
        else:
            parent.text = (parent.text or "") + tail
        parent.remove(x)
    for x in el.xpath(".//xref"):
        for c in list(x):
            x.remove(c)
        x.text = ""
    text = "".join(el.itertext())
    text = re.sub(r"[\[(][\s,;\u2013\-]*[\])]", "", text)  # empty brackets left by dropped refs
    return _clean(text)


def parse_jats(xml: bytes) -> list[dict]:
    """Return body sections as [{'title': 'Methods > Participants', 'text': '...'}]."""
    parser = etree.XMLParser(recover=True, resolve_entities=False, no_network=True)
    root = etree.fromstring(xml, parser)
    if root is None:
        return []
    body = root.find(".//body")
    if body is None:
        return []
    sections: list[dict] = []

    def walk(sec, trail):
        t = sec.find("title")
        title = _clean("".join(t.itertext())) if t is not None else ""
        if title and SKIP_SECTION_TITLES.search(title):
            return
        path = trail + ([title] if title else [])
        paras = [_text(p) for p in sec.findall("p")]
        paras = [p for p in paras if len(p) > 40]
        if paras:
            sections.append({"title": " > ".join(path) or "Body", "text": "\n\n".join(paras)})
        for child in sec.findall("sec"):
            walk(child, path)

    loose = [_text(p) for p in body.findall("p")]
    loose = [p for p in loose if len(p) > 40]
    if loose:
        sections.append({"title": "Body", "text": "\n\n".join(loose)})
    for sec in body.findall("sec"):
        walk(sec, [])
    # Table captions often hold the key numbers; keep them as a section.
    caps = [_clean("".join(c.itertext())) for c in root.xpath(".//table-wrap/caption|.//fig/caption")]
    caps = [c for c in caps if len(c) > 30]
    if caps:
        sections.append({"title": "Table and figure captions", "text": "\n\n".join(caps)})
    return sections


def paper_path(paper_id: str):
    return config.PAPERS_DIR / f"{paper_id}.json"


def save(paper: Paper) -> None:
    config.PAPERS_DIR.mkdir(parents=True, exist_ok=True)
    paper_path(paper.pmcid).write_text(json.dumps(asdict(paper), indent=1))


def load_all() -> list[Paper]:
    """Load saved papers. Study design is recomputed so `ingest.py --reindex` picks up
    classifier changes without re-downloading."""
    papers = []
    for f in sorted(config.PAPERS_DIR.glob("*.json")):
        data = json.loads(f.read_text())
        known = {k: v for k, v in data.items() if k in Paper.__dataclass_fields__}
        papers.append(reclassify(Paper(**known)))
    return papers
