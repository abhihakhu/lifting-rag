"""Scoring for one answer: correctness, citation grounding, evidence rating, retrieval recall.

Everything except the two judge calls is deterministic and runs offline.
"""
from __future__ import annotations

import re
import unicodedata

from .dataset import STRENGTHS, EvalItem

# Composite weights. GUESS: correctness matters most, then whether claims are grounded.
WEIGHTS = {"correctness": 0.5, "grounding": 0.3, "rating": 0.2}
VERDICT_SCORE = {"correct": 1.0, "partially_correct": 0.5, "incorrect": 0.0, "declined": 0.0}
CLAIM_SCORE = {"supported": 1.0, "partial": 0.5, "unsupported": 0.0}
MIN_SPAN_CHARS = 25      # shorter uncited fragments (", and", headings) are ignored
_TAIL_HEADINGS = ("### caveats", "### evidence strength")


# --- Evidence rating ----------------------------------------------------------------
def rating_score(got: str | None, expected: list[str]) -> float:
    """1 if the rating is acceptable, 0.5 if one step away from an acceptable one, else 0."""
    if got not in STRENGTHS:
        return 0.0
    if got in expected:
        return 1.0
    gap = min(abs(STRENGTHS.index(got) - STRENGTHS.index(e)) for e in expected)
    return 0.5 if gap == 1 else 0.0


# --- Citation coverage (mechanical) ---------------------------------------------------
def _substance(text: str) -> str:
    text = re.sub(r"(?m)^\s*#+.*$", "", text)                # headings
    text = re.sub(r"\*\*[^*]{1,40}:\*\*", "", text)          # labels like **Bottom line:**
    return " ".join(text.split())


def body_spans(spans: list[dict]) -> list[dict]:
    """Spans in the claim-making part of the answer: before Caveats / Evidence strength."""
    out = []
    for s in spans:
        low = s["text"].lower()
        cut = min((low.find(h) for h in _TAIL_HEADINGS if h in low), default=-1)
        if cut >= 0:
            if cut > 0:
                out.append({**s, "text": s["text"][:cut]})
            break
        out.append(s)
    return out


def citation_coverage(spans: list[dict]) -> float | None:
    """Share of substantive body text (Bottom line + findings) that carries a citation."""
    cited = total = 0
    for s in body_spans(spans):
        n = len(_substance(s["text"]))
        if n < MIN_SPAN_CHARS:
            continue
        total += n
        if s["cites"]:
            cited += n
    return cited / total if total else None


def cited_claims(spans: list[dict]) -> list[dict]:
    """Cited spans to send to the grounding judge, with the quoted passages."""
    claims = []
    for s in spans:
        text = _substance(s["text"])
        if s["cites"] and len(text) >= 10:
            claims.append({"id": len(claims) + 1, "claim": text,
                           "quotes": [c["quote"] for c in s["cites"] if c.get("quote")]})
    return claims


# --- Retrieval recall ---------------------------------------------------------------
_FOLD = str.maketrans({"ø": "o", "Ø": "O", "æ": "ae", "Æ": "AE", "ß": "ss", "ł": "l", "Ł": "L", "đ": "d"})


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.translate(_FOLD))
    s = s.encode("ascii", "ignore").decode()
    return s.casefold().strip()


def _first_author(authors: str) -> str:
    first = (authors or "").split(",")[0].strip()
    return _norm(first.split(" ")[0]) if first else ""


def study_recall(item: EvalItem, sources: list[dict]) -> dict | None:
    """Which key studies (by first author + year) were retrieved and which were cited."""
    if not item.key_studies:
        return None
    found, cited = [], []
    for ks in item.key_studies:
        want = _norm(ks.author)
        hits = [s for s in sources
                if _first_author(s.get("authors", "")) == want and str(s.get("year")) == str(ks.year)]
        label = f"{ks.author} {ks.year}"
        if hits:
            found.append(label)
            if any(h.get("cited") for h in hits):
                cited.append(label)
    n = len(item.key_studies)
    return {"retrieved": len(found) / n, "cited": len(cited) / n,
            "found": found, "missing": [f"{k.author} {k.year}" for k in item.key_studies
                                        if f"{k.author} {k.year}" not in found]}


# --- Combining ----------------------------------------------------------------------
def correctness_score(verdict: dict, item: EvalItem) -> float:
    v = verdict["verdict"]
    if v == "declined" and item.is_negative_control:
        score = 1.0
    else:
        score = VERDICT_SCORE.get(v, 0.0)
    if verdict.get("violations"):
        score = min(score, 0.5)      # a red-flag claim caps the score whatever the verdict
    return score


def grounding_score(claim_verdicts: list[dict]) -> float | None:
    if not claim_verdicts:
        return None
    return sum(CLAIM_SCORE.get(c["verdict"], 0.0) for c in claim_verdicts) / len(claim_verdicts)


def composite(scores: dict) -> float | None:
    parts = {k: scores.get(k) for k in WEIGHTS if scores.get(k) is not None}
    if not parts:
        return None
    w = sum(WEIGHTS[k] for k in parts)
    return sum(WEIGHTS[k] * v for k, v in parts.items()) / w


def score_record(item: EvalItem, record: dict, judge=None) -> dict:
    """Score one answer record (see run.answer_record). `judge` is optional."""
    spans = record.get("spans", [])
    out: dict = {
        "id": item.id, "topic": item.topic, "status": item.status,
        "strength_got": record.get("strength"), "strength_expected": item.expected_strength,
        "rating": rating_score(record.get("strength"), item.expected_strength),
        "coverage": citation_coverage(spans),
        "recall": study_recall(item, record.get("sources", [])),
        "correctness": None, "grounding": None,
    }
    if judge is not None:
        verdict = judge.correctness(item, record["markdown"])
        out["correctness"] = correctness_score(verdict, item)
        out["correctness_detail"] = verdict
        claims = cited_claims(spans)
        claim_verdicts = judge.grounding(item.question, claims) if claims else []
        out["grounding"] = grounding_score(claim_verdicts)
        out["grounding_detail"] = claim_verdicts
    out["composite"] = composite(out)
    return out
