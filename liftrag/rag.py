"""Retrieval + grounded generation for the two modes."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import anthropic
from pydantic import BaseModel, Field

from . import config, prompts
from .index import get_collection
from .program_input import StructuredProgram

# Small retrieval bonus by study design (rank from corpus.classify_design). GUESS: enough
# to break near-ties in favour of meta-analyses and RCTs without burying relevant trials.
DESIGN_BONUS = {1: 0.06, 2: 0.05, 3: 0.04, 4: 0.02}

FALLBACK_BETA = "server-side-fallback-2026-07-01"


@dataclass
class Hit:
    id: str
    text: str
    meta: dict
    score: float


@dataclass
class Source:
    n: int
    meta: dict
    passages: list[str]
    cited: bool = False


@dataclass
class Answer:
    markdown: str
    sources: list[Source]
    evidence_strength: str | None = None
    extracted: dict | None = None      # program critic: parsed program summary
    model: str = ""
    usage: dict = field(default_factory=dict)


# --- Retrieval ---------------------------------------------------------------
def retrieve(queries: list[str], top_k: int = config.TOP_K, collection=None) -> list[Hit]:
    col = collection or get_collection()
    best: dict[str, Hit] = {}
    res = col.query(query_texts=queries, n_results=config.CANDIDATES,
                    include=["documents", "metadatas", "distances"])
    for ids, docs, metas, dists in zip(res["ids"], res["documents"], res["metadatas"], res["distances"]):
        for i, d, m, dist in zip(ids, docs, metas, dists):
            score = (1 - dist) + DESIGN_BONUS.get(m.get("design_rank", 9), 0)
            if i not in best or score > best[i].score:
                best[i] = Hit(i, d, m, score)
    per_paper: dict[str, int] = {}
    out = []
    for h in sorted(best.values(), key=lambda h: h.score, reverse=True):
        p = h.meta["pmcid"]
        if per_paper.get(p, 0) >= config.MAX_CHUNKS_PER_PAPER:
            continue
        per_paper[p] = per_paper.get(p, 0) + 1
        out.append(h)
        if len(out) >= top_k:
            break
    return out


def group_sources(hits: list[Hit]) -> list[Source]:
    by_paper: dict[str, Source] = {}
    for h in hits:
        p = h.meta["pmcid"]
        if p not in by_paper:
            by_paper[p] = Source(n=len(by_paper) + 1, meta=h.meta, passages=[])
        body = h.text.split("\n\n", 1)[-1]  # drop the title/section prefix used for embedding
        by_paper[p].passages.append(f"[{h.meta.get('section', '')}]\n{body}")
    return list(by_paper.values())


def short_cite(meta: dict) -> str:
    a = meta.get("authors", "") or "Unknown"
    first = a.split(",")[0].strip()
    return f"{first}{' et al.' if ',' in a else ''} ({meta.get('year') or 'n.d.'})"


def document_blocks(sources: list[Source], citations: bool = True) -> list[dict]:
    """One citable document per paper, so every citation maps back to a paper.
    Pass citations=False for structured-output calls (the two features can't be combined)."""
    blocks = []
    for s in sources:
        m = s.meta
        blocks.append({
            "type": "document",
            "source": {"type": "text", "media_type": "text/plain", "data": "\n\n---\n\n".join(s.passages)},
            "title": f"[{s.n}] {short_cite(m)}: {m.get('title', '')}",
            "context": (f"Study design (auto-classified from title/abstract, may be wrong): {m.get('design')}. "
                        f"Journal: {m.get('journal')}. Year: {m.get('year')}. "
                        "These are excerpts, not the full paper."),
            "citations": {"enabled": citations},
        })
    return blocks


# --- Claude calls ------------------------------------------------------------
_client: anthropic.Anthropic | None = None


def client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY (or an `ant auth login` profile)
    return _client


def _generate(system: str, content: list[dict], effort: str = config.EFFORT):
    with client().beta.messages.stream(
        model=config.MODEL,
        max_tokens=16000,
        system=system,
        thinking={"type": "adaptive"},
        output_config={"effort": effort},
        # On a safety-classifier decline the API retries on a fallback model in the same call.
        betas=[FALLBACK_BETA],
        fallbacks="default",
        messages=[{"role": "user", "content": content}],
    ) as stream:
        msg = stream.get_final_message()
    if msg.stop_reason == "refusal":
        raise RuntimeError("The model declined to answer this request.")
    return msg


def render_with_citations(msg, sources: list[Source]) -> str:
    """Turn cited text blocks into markdown with [n] markers after each cited span."""
    out = []
    for block in msg.content:
        if block.type != "text":
            continue
        out.append(block.text)
        nums = []
        for c in getattr(block, "citations", None) or []:
            idx = getattr(c, "document_index", None)
            if idx is not None and idx < len(sources):
                sources[idx].cited = True
                if sources[idx].n not in nums:
                    nums.append(sources[idx].n)
        if nums:
            out.append(" " + "".join(f"[{n}]" for n in sorted(nums)))
    return "".join(out).strip()


def parse_strength(text: str) -> str | None:
    m = re.search(r"Evidence strength:?\**\s*:?\s*\**\s*(Strong|Moderate|Limited|Insufficient)", text, re.I)
    return m.group(1).capitalize() if m else None


def _usage(msg) -> dict:
    u = msg.usage
    return {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens}


# --- Mode 1: evidence answerer ----------------------------------------------
def answer_question(question: str, collection=None) -> Answer:
    hits = retrieve([question], collection=collection)
    sources = group_sources(hits)
    if not sources:
        return Answer("The index is empty. Run `python ingest.py` first.", [])
    content = document_blocks(sources) + [{"type": "text", "text": prompts.question_prompt(question)}]
    msg = _generate(prompts.EVIDENCE_SYSTEM, content)
    md = render_with_citations(msg, sources)
    return Answer(md, sources, parse_strength(md), model=msg.model, usage=_usage(msg))


# --- Mode 2: program critic --------------------------------------------------
class MuscleDose(BaseModel):
    muscle: str
    weekly_hard_sets: float = Field(description="Direct working sets per week; count compound lifts toward prime movers")
    sessions_per_week: float = Field(description="How many sessions per week train this muscle directly")


class ProgramSummary(BaseModel):
    goal: str = Field(description="Hypertrophy, strength, both, or unclear")
    lifter_level_guess: str = Field(description="beginner/intermediate/advanced/unclear, with the clue used")
    days_per_week: float
    split: str
    muscles: list[MuscleDose]
    rep_ranges: str
    proximity_to_failure: str = Field(description="What the program says about RIR/RPE/failure, or 'not stated'")
    progression_scheme: str = Field(description="How load/reps/sets increase over time, or 'not stated'")
    rest_periods: str
    unclear_points: list[str] = Field(description="Assumptions you had to make while reading the program")
    search_queries: list[str] = Field(description="4-6 short literature search queries for judging this program")


BASELINE_CRITIC_QUERIES = [
    "weekly set volume dose-response muscle hypertrophy",
    "training frequency per muscle group per week hypertrophy volume-equated",
    "progressive overload load progression strength gains trained individuals",
    "proximity to failure repetitions in reserve hypertrophy",
]


def summarize_program(program: str) -> ProgramSummary:
    resp = client().beta.messages.parse(
        model=config.MODEL,
        max_tokens=8000,
        system=prompts.EXTRACT_SYSTEM,
        output_config={"effort": "low"},
        betas=[FALLBACK_BETA],
        fallbacks="default",
        messages=[{"role": "user", "content": f"<program>\n{program}\n</program>"}],
        output_format=ProgramSummary,
    )
    if resp.stop_reason == "refusal" or resp.parsed_output is None:
        raise RuntimeError("Could not read the program.")
    return resp.parsed_output


def critique_program(program: str | StructuredProgram, collection=None) -> Answer:
    """Review a program given as free text or as a StructuredProgram (form / spreadsheet)."""
    structured = program if isinstance(program, StructuredProgram) else None
    text = structured.to_text() if structured else program
    summary = summarize_program(text)
    if structured:
        summary.days_per_week = float(len(structured.days))
        if structured.fully_tagged:
            # Counted in code from the lifter's own muscle tags, so no guessing about compounds.
            summary.muscles = [MuscleDose(**d) for d in structured.muscle_doses()]
            summary.unclear_points = ["Weekly sets per muscle counted from the lifter's Muscles tags."] + [
                u for u in summary.unclear_points if "set" not in u.lower()]
    queries = BASELINE_CRITIC_QUERIES + summary.search_queries[:6]
    hits = retrieve(queries, top_k=config.TOP_K + 6, collection=collection)
    sources = group_sources(hits)
    if not sources:
        return Answer("The index is empty. Run `python ingest.py` first.", [], extracted=summary.model_dump())
    content = document_blocks(sources) + [{"type": "text", "text": prompts.critic_prompt(text, summary.model_dump_json(indent=1))}]
    msg = _generate(prompts.CRITIC_SYSTEM, content)
    md = render_with_citations(msg, sources)
    return Answer(md, sources, parse_strength(md), extracted=summary.model_dump(), model=msg.model, usage=_usage(msg))
