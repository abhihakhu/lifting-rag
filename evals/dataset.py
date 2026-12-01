"""Load and validate the eval question set."""
from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator

QUESTIONS_PATH = Path(__file__).with_name("questions.yaml")
STRENGTHS = ["Insufficient", "Limited", "Moderate", "Strong"]   # weakest to strongest


class KeyStudy(BaseModel):
    author: str          # first author surname
    year: int


class EvalItem(BaseModel):
    id: str
    topic: str
    question: str
    expected_conclusion: str
    key_points: list[str] = Field(min_length=1)
    must_not_claim: list[str] = Field(default_factory=list)
    expected_strength: list[str] = Field(min_length=1)
    key_studies: list[KeyStudy] = Field(default_factory=list)
    review_note: str = ""
    status: str = "draft"

    @field_validator("expected_strength")
    @classmethod
    def _valid_strengths(cls, v: list[str]) -> list[str]:
        bad = [s for s in v if s not in STRENGTHS]
        if bad:
            raise ValueError(f"unknown strength {bad}; use {STRENGTHS}")
        return v

    @field_validator("status")
    @classmethod
    def _valid_status(cls, v: str) -> str:
        if v not in ("draft", "reviewed"):
            raise ValueError("status must be draft or reviewed")
        return v

    @property
    def is_negative_control(self) -> bool:
        return self.expected_strength == ["Insufficient"]


def load_items(path: Path = QUESTIONS_PATH) -> list[EvalItem]:
    raw = yaml.safe_load(Path(path).read_text())
    items = [EvalItem(**q) for q in raw["questions"]]
    ids = [i.id for i in items]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate ids: {sorted(dupes)}")
    return items
