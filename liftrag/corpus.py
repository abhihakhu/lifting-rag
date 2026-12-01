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
    design_rank: int = 5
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
# Rank 1 = strongest design for causal questions. Heuristic on title, abstract and
# publication-type tags; it is a guess, shown to the user as such.
DESIGN_RULES = [
    (1, "Meta-analysis", r"meta-?analy|meta-regression"),
    (2, "Systematic review", r"systematic review|umbrella review|scoping review"),
    (3, "Randomized controlled trial", r"randomi[sz]ed|random allocation|randomly (assigned|allocated)"),
    (4, "Controlled / within-subject trial", r"within-subject|crossover|cross-over|unilateral|contralateral|controlled trial"),
    (5, "Observational study", r"cross-sectional|cohort|observational|case-control|retrospective"),
    (6, "Narrative review / position stand", r"\breview\b|position stand|consensus|commentary|perspective"),
]


def classify_design(title: str, abstract: str, pub_types: list[str]) -> tuple[str, int]:
    text = " ".join([title, " ".join(pub_types), abstract[:1500]]).lower()
    # Title is the most reliable signal; check it alone first.
    for rank, label, pat in DESIGN_RULES:
        if re.search(pat, title.lower()) or any(re.search(pat, p.lower()) for p in pub_types):
            return label, rank
    for rank, label, pat in DESIGN_RULES:
        if re.search(pat, text):
            return label, rank
    return "Unclassified", 7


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
    paper.design, paper.design_rank = classify_design(title, abstract, pub_types)
    return paper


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
    papers = []
    for f in sorted(config.PAPERS_DIR.glob("*.json")):
        data = json.loads(f.read_text())
        known = {k: v for k, v in data.items() if k in Paper.__dataclass_fields__}
        papers.append(Paper(**known))
    return papers
