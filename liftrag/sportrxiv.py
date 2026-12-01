"""SportRxiv preprints via the server's OAI-PMH feed (PKP Open Preprint Systems).

    records = list_records(since="2026-01-01")     # metadata, follows resumption tokens
    papers  = [record_to_paper(r) for r in records if is_relevant(r)]
    pdf     = fetch_pdf(record)                    # bytes, parsed with liftrag.pdfs

Preprints are not peer reviewed. They are labelled as such in the journal field, which is
shown to Claude and in the source list, so answers can weigh them accordingly.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import requests
from lxml import etree

from . import config, corpus, pdfs

NS = {
    "oai": "http://www.openarchives.org/OAI/2.0/",
    "dc": "http://purl.org/dc/elements/1.1/",
}


@dataclass
class Record:
    oai_id: str
    deleted: bool = False
    title: str = ""
    creators: list[str] = field(default_factory=list)
    subjects: list[str] = field(default_factory=list)
    description: str = ""
    date: str = ""
    identifiers: list[str] = field(default_factory=list)
    relations: list[str] = field(default_factory=list)

    @property
    def number(self) -> str:
        m = re.search(r"(\d+)$", self.oai_id)
        return m.group(1) if m else re.sub(r"\W+", "-", self.oai_id)

    @property
    def paper_id(self) -> str:
        return f"SRXIV-{self.number}"

    @property
    def landing_url(self) -> str:
        return next((i for i in self.identifiers if "/preprint/view/" in i), "")

    @property
    def doi(self) -> str:
        for i in self.identifiers + self.relations:
            m = re.search(r"(10\.51224/SRXIV\.\d+)", i, re.I)
            if m:
                return m.group(1)
        return ""


# --- Feed --------------------------------------------------------------------
def parse_page(xml: bytes) -> tuple[list[Record], str | None]:
    """Records and the resumption token (None when this is the last page)."""
    root = etree.fromstring(xml, etree.XMLParser(recover=True, resolve_entities=False, no_network=True))
    err = root.find("oai:error", NS)
    if err is not None:
        if err.get("code") == "noRecordsMatch":
            return [], None
        raise RuntimeError(f"SportRxiv OAI error {err.get('code')}: {err.text}")
    out = []
    for rec in root.iterfind(".//oai:record", NS):
        header = rec.find("oai:header", NS)
        r = Record(oai_id=header.findtext("oai:identifier", "", NS),
                   deleted=header.get("status") == "deleted")
        dc = rec.find(".//{http://www.openarchives.org/OAI/2.0/oai_dc/}dc")
        if dc is not None:
            def all_(tag):
                return [corpus._clean("".join(e.itertext())) for e in dc.iterfind(f"dc:{tag}", NS)]
            r.title = next(iter(all_("title")), "")
            r.creators = all_("creator")
            r.subjects = all_("subject")
            r.description = " ".join(all_("description"))
            r.date = next(iter(all_("date")), "")
            r.identifiers = all_("identifier")
            r.relations = all_("relation")
        out.append(r)
    token_el = root.find(".//oai:resumptionToken", NS)
    token = (token_el.text or "").strip() if token_el is not None else ""
    return out, token or None


def list_records(since: str | None = None, max_pages: int = 500) -> list[Record]:
    params = {"verb": "ListRecords", "metadataPrefix": "oai_dc"}
    if since:
        params["from"] = since
    records: list[Record] = []
    for _ in range(max_pages):
        page, token = parse_page(corpus._get(config.SPORTRXIV_OAI, params).content)
        records.extend(page)
        if not token:
            break
        params = {"verb": "ListRecords", "resumptionToken": token}
    return records


def is_relevant(r: Record) -> bool:
    if r.deleted or not r.title:
        return False
    text = " ".join([r.title, r.description, " ".join(r.subjects)])
    return re.search(config.SPORTRXIV_FILTER, text, re.I) is not None


# --- Metadata -> Paper -------------------------------------------------------
def _author(name: str) -> str:
    """'Smith, John A.' or 'John A. Smith' -> 'Smith JA' (Europe PMC style)."""
    name = corpus._clean(name)
    if "," in name:
        family, given = [x.strip() for x in name.split(",", 1)]
    else:
        parts = name.split()
        family, given = (parts[-1], " ".join(parts[:-1])) if len(parts) > 1 else (name, "")
    initials = "".join(w[0] for w in re.split(r"[\s.\-]+", given) if w)
    return f"{family} {initials}".strip()


def record_to_paper(r: Record) -> corpus.Paper:
    year = int(r.date[:4]) if r.date[:4].isdigit() else None
    paper = corpus.Paper(
        pmcid=r.paper_id,
        title=r.title,
        authors=", ".join(_author(c) for c in r.creators),
        year=year,
        journal=config.SPORTRXIV_JOURNAL,
        doi=r.doi,
        pub_types=["Preprint"],
        abstract=r.description,
        source="SportRxiv",
        link=r.landing_url or (f"https://doi.org/{r.doi}" if r.doi else ""),
    )
    paper.design, paper.design_rank = corpus.classify_design(r.title, r.description, [])
    return paper


# --- Full text ---------------------------------------------------------------
def pdf_url(r: Record) -> str:
    """Galley download link. OPS lists galleys as .../preprint/view/<id>/<galley> relations;
    failing that, read the landing page's citation_pdf_url meta tag."""
    for u in r.relations + r.identifiers:
        m = re.search(r"(https?://\S+?/preprint/)view(/\d+/\d+)$", u)
        if m:
            return f"{m.group(1)}download{m.group(2)}"
    if r.landing_url:
        try:
            html = corpus._get(r.landing_url).text
        except requests.RequestException:
            return ""
        m = re.search(r'<meta[^>]+name="citation_pdf_url"[^>]+content="([^"]+)"', html)
        if m:
            return m.group(1).replace("/preprint/view/", "/preprint/download/")
    return ""


def fetch_paper(r: Record) -> corpus.Paper:
    """Metadata plus parsed full text when the PDF can be fetched; abstract-only otherwise."""
    paper = record_to_paper(r)
    url = pdf_url(r)
    if not url:
        return paper
    try:
        resp = corpus._get(url)
    except requests.RequestException:
        return paper
    if not resp.content.startswith(b"%PDF"):
        return paper
    try:
        _, sections, _ = pdfs.parse_pdf_text(pdfs.read_pdf(resp.content)[0])
    except Exception:  # noqa: BLE001 - a broken PDF should not stop a refresh
        return paper
    paper.sections = sections
    return paper
