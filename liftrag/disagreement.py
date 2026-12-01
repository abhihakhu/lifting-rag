"""'Show the disagreement' mode: when studies conflict, lay out each side with its studies,
sample sizes and populations instead of blending them into one answer.

The citations API can't be combined with structured output, so grounding is checked here
instead: every study entry carries a verbatim quote, and we verify each quote against the
retrieved passages for the paper it names.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from . import config, prompts, rag


class StudyFinding(BaseModel):
    ref: int = Field(description="Reference number of the document, e.g. 3 for '[3] ...'")
    design: str = Field(description="Design as the excerpt describes it, e.g. 'RCT, within-subject', 'meta-analysis of 15 studies'")
    sample_size: int | None = Field(description="Participants analysed (for a meta-analysis: pooled participants). "
                                                "null if the excerpts don't state it. Never estimate.")
    sample_note: str = Field(description="Short context for the number, e.g. '21 trained men', '15 studies, 480 participants', "
                                         "or 'not stated in the excerpts'")
    population: str = Field(description="Who was studied: training status, sex, age")
    duration: str = Field(description="Intervention length, or 'not stated'")
    outcome: str = Field(description="What was measured, e.g. 'quadriceps CSA by MRI', '1RM squat'")
    finding: str = Field(description="One sentence: what this study found on the question")
    quote: str = Field(description="A short verbatim quote (under 40 words) from this document's excerpts that supports the finding")


class Side(BaseModel):
    position: str = Field(description="The position in a few words, e.g. 'Failure adds growth'")
    summary: str = Field(description="Two sentences: what this group of studies shows")
    studies: list[StudyFinding]


class DisagreementReport(BaseModel):
    contested: bool = Field(description="True if the documents genuinely conflict on the question")
    sides: list[Side] = Field(description="Two to four positions when contested; one when the studies agree")
    why_they_differ: list[str] = Field(description="Concrete reasons the results differ: population, protocol, "
                                                   "volume equating, outcome measure, duration, design. Empty if not contested.")
    what_would_settle_it: str = Field(description="The study that would resolve the disagreement, in one sentence")
    bottom_line: str = Field(description="Two or three sentences weighing the sides by design, size and relevance to trained lifters")
    evidence_strength: str = Field(description="Exactly one of Strong, Moderate, Limited, Insufficient")
    unused_refs: list[int] = Field(description="Reference numbers of documents that were irrelevant to the question")


@dataclass
class CheckedStudy:
    finding: StudyFinding
    source: rag.Source
    quote_verified: bool


@dataclass
class CheckedSide:
    position: str
    summary: str
    studies: list[CheckedStudy]

    @property
    def known_n(self) -> int:
        return sum(s.finding.sample_size or 0 for s in self.studies)

    @property
    def n_unknown(self) -> int:
        return sum(s.finding.sample_size is None for s in self.studies)

    @property
    def has_pooled(self) -> bool:
        return any(re.search(r"meta|systematic|pooled", s.finding.design, re.I) for s in self.studies)

    def n_label(self) -> str:
        k = len(self.studies)
        txt = f"{k} {'study' if k == 1 else 'studies'}"
        if self.known_n:
            txt += f" · {self.known_n:,} participants"
            if self.n_unknown:
                txt += f" (+{self.n_unknown} with n not stated)"
        elif k:
            txt += " · n not stated"
        return txt


@dataclass
class DisagreementAnswer:
    question: str
    contested: bool
    sides: list[CheckedSide]
    why_they_differ: list[str]
    what_would_settle_it: str
    bottom_line: str
    evidence_strength: str | None
    sources: list[rag.Source]
    dropped: list[str] = field(default_factory=list)   # entries removed because they named no real document
    model: str = ""
    usage: dict = field(default_factory=dict)

    @property
    def unverified(self) -> int:
        return sum(not s.quote_verified for side in self.sides for s in side.studies)

    def to_markdown(self) -> str:
        out = [f"**Bottom line:** {self.bottom_line}", ""]
        if not self.contested:
            out += ["*The retrieved studies don't meaningfully disagree on this question.*", ""]
        for i, side in enumerate(self.sides):
            out += [f"### {'ABCD'[i] if i < 4 else i + 1}. {side.position}  ({side.n_label()})", side.summary, ""]
            for s in side.studies:
                f = s.finding
                n = f"n={f.sample_size}" if f.sample_size else "n not stated"
                flag = "" if s.quote_verified else "  ⚠ quote not found in excerpt"
                out.append(f"- **[{s.source.n}] {rag.short_cite(s.source.meta)}**, {f.design}, {n} ({f.sample_note}); "
                           f"{f.population}; {f.duration}; {f.outcome}. {f.finding}")
                out.append(f"  > \"{f.quote}\"{flag}")
            out.append("")
        if self.why_they_differ:
            out += ["### Why they differ"] + [f"- {w}" for w in self.why_they_differ] + [""]
        if self.what_would_settle_it:
            out += [f"**What would settle it:** {self.what_would_settle_it}", ""]
        if self.evidence_strength:
            out.append(f"### Evidence strength: {self.evidence_strength}")
        return "\n".join(out).strip()


# --- Quote verification ------------------------------------------------------
def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    s = re.sub(r"[‘’“”\"'`]", "", s)
    s = re.sub(r"[‐-―−]", "-", s)
    return re.sub(r"\s+", " ", s).strip(" .,;:")


def quote_in_passages(quote: str, passages: list[str]) -> bool:
    """True if the quote (allowing '...' elisions) appears in the passages, ignoring case,
    whitespace, quote marks and dash style."""
    hay = _norm(" ".join(passages))
    pieces = [_norm(p) for p in re.split(r"\.\.\.|…|\[\.\.\.\]", quote)]
    pieces = [p for p in pieces if len(p) >= 12]
    return bool(pieces) and all(p in hay for p in pieces)


def check_report(report: DisagreementReport, sources: list[rag.Source]) -> tuple[list[CheckedSide], list[str]]:
    by_n = {s.n: s for s in sources}
    sides, dropped = [], []
    for side in report.sides:
        checked = []
        for f in side.studies:
            src = by_n.get(f.ref)
            if src is None:
                dropped.append(f"[{f.ref}] {f.finding}")
                continue
            ok = quote_in_passages(f.quote, src.passages)
            src.cited = True
            checked.append(CheckedStudy(f, src, ok))
        if checked:
            sides.append(CheckedSide(side.position, side.summary, checked))
    return sides, dropped


# --- Pipeline ----------------------------------------------------------------
def retrieval_queries(question: str) -> list[str]:
    # Phrasings that pull in both null and positive results, so one side isn't missed.
    return [question, f"{question} no significant difference", f"{question} greater increase superior"]


def analyze(question: str, collection=None) -> DisagreementAnswer:
    hits = rag.retrieve(retrieval_queries(question), top_k=config.TOP_K + 6, collection=collection)
    sources = rag.group_sources(hits)
    if not sources:
        return DisagreementAnswer(question, False, [], [], "", "The index is empty. Run `python ingest.py` first.",
                                  None, [])
    content = rag.document_blocks(sources, citations=False) + [
        {"type": "text", "text": prompts.question_prompt(question)}]
    resp = rag.client().beta.messages.parse(
        model=config.MODEL,
        max_tokens=16000,
        system=prompts.DISAGREE_SYSTEM,
        thinking={"type": "adaptive"},
        output_config={"effort": config.EFFORT},
        betas=[rag.FALLBACK_BETA],
        fallbacks="default",
        messages=[{"role": "user", "content": content}],
        output_format=DisagreementReport,
    )
    if resp.stop_reason == "refusal" or resp.parsed_output is None:
        raise RuntimeError("The model declined or returned no analysis.")
    r = resp.parsed_output
    sides, dropped = check_report(r, sources)
    strength = r.evidence_strength.strip().capitalize()
    strength = strength if strength in {"Strong", "Moderate", "Limited", "Insufficient"} else None
    return DisagreementAnswer(question, r.contested and len(sides) > 1, sides, r.why_they_differ,
                              r.what_would_settle_it, r.bottom_line, strength, sources, dropped,
                              model=resp.model, usage=rag._usage(resp))
