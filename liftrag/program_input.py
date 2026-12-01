"""Structured program input: a table of exercises (from a form or a CSV/Excel upload).

A structured program removes the guesswork from reading a pasted wall of text. When every
row is tagged with the muscles it trains, weekly sets and frequency per muscle are counted
here in code instead of by the model.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field

import pandas as pd

COLUMNS = ["Day", "Exercise", "Sets", "Reps", "Effort", "Rest", "Muscles", "Notes"]

COLUMN_HELP = {
    "Day": "Session name, e.g. 'Mon Upper' or 'Day 1'. Leave blank to repeat the row above.",
    "Exercise": "e.g. Bench press",
    "Sets": "Working sets (no warm-ups). A range like 3-4 is fine.",
    "Reps": "e.g. 6-8",
    "Effort": "RIR or RPE, e.g. '2 RIR', 'RPE 8', 'to failure'",
    "Rest": "e.g. 2-3 min",
    "Muscles": "Optional: muscles this counts toward, e.g. 'chest, triceps:0.5, front delts:0.5'",
    "Notes": "Load, tempo, technique, anything else",
}

# Header spellings people actually use in spreadsheets -> our column names.
_ALIASES = {
    "day": "Day", "session": "Day", "workout": "Day", "training day": "Day", "day name": "Day",
    "exercise": "Exercise", "movement": "Exercise", "lift": "Exercise", "exercise name": "Exercise",
    "sets": "Sets", "set": "Sets", "working sets": "Sets", "# sets": "Sets", "no. sets": "Sets",
    "reps": "Reps", "rep": "Reps", "repetitions": "Reps", "rep range": "Reps", "reps per set": "Reps",
    "effort": "Effort", "rir": "Effort", "rpe": "Effort", "intensity": "Effort", "rir/rpe": "Effort",
    "rpe/rir": "Effort", "proximity to failure": "Effort",
    "rest": "Rest", "rest period": "Rest", "rest (min)": "Rest", "rest time": "Rest",
    "muscles": "Muscles", "muscle": "Muscles", "muscle group": "Muscles", "muscle groups": "Muscles",
    "target": "Muscles", "targets": "Muscles", "primary muscles": "Muscles",
    "notes": "Notes", "note": "Notes", "comments": "Notes",
}

GOALS = ["Hypertrophy", "Strength", "Both", "Unsure"]
LEVELS = ["Beginner (<1 year)", "Intermediate (1-3 years)", "Advanced (3+ years)", "Unsure"]


@dataclass
class Row:
    day: str
    exercise: str
    sets: float | None
    sets_raw: str
    reps: str = ""
    effort: str = ""
    rest: str = ""
    muscles: dict[str, float] = field(default_factory=dict)   # muscle -> set multiplier
    notes: str = ""


@dataclass
class StructuredProgram:
    rows: list[Row]
    goal: str = "Unsure"
    level: str = "Unsure"
    progression: str = ""
    other_notes: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def days(self) -> list[str]:
        return list(dict.fromkeys(r.day for r in self.rows))

    @property
    def fully_tagged(self) -> bool:
        return bool(self.rows) and all(r.muscles for r in self.rows)

    def muscle_doses(self) -> list[dict]:
        """Weekly sets and sessions per muscle from the Muscles column. Only meaningful when
        every row is tagged; otherwise returns doses for the tagged rows only."""
        sets: dict[str, float] = {}
        days: dict[str, set[str]] = {}
        for r in self.rows:
            if r.sets is None:
                continue
            for m, w in r.muscles.items():
                sets[m] = sets.get(m, 0.0) + r.sets * w
                if w >= 0.5:  # a token half-set doesn't make it a training day for that muscle
                    days.setdefault(m, set()).add(r.day)
        return [{"muscle": m, "weekly_hard_sets": round(s, 1), "sessions_per_week": float(len(days.get(m, ())))}
                for m, s in sorted(sets.items(), key=lambda kv: -kv[1])]

    def to_text(self) -> str:
        """Unambiguous plain-text rendering for the model and for display."""
        lines = [
            "Structured program (entered as a table; each table describes one training week).",
            f"Goal: {self.goal}",
            f"Training experience: {self.level}",
            f"Training days per week: {len(self.days)}",
        ]
        if self.progression.strip():
            lines.append(f"Progression: {self.progression.strip()}")
        if self.other_notes.strip():
            lines.append(f"Other notes: {self.other_notes.strip()}")
        for day in self.days:
            lines.append(f"\n{day}")
            lines.append("| Exercise | Sets | Reps | Effort | Rest | Counts toward | Notes |")
            lines.append("|---|---|---|---|---|---|---|")
            for r in (r for r in self.rows if r.day == day):
                mus = ", ".join(m if w == 1 else f"{m} x{w:g}" for m, w in r.muscles.items())
                cells = [r.exercise, r.sets_raw, r.reps, r.effort, r.rest, mus, r.notes]
                lines.append("| " + " | ".join(c.replace("|", "/") or "-" for c in cells) + " |")
        return "\n".join(lines)


# --- Parsing -----------------------------------------------------------------
def _clean(v) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return ""
    s = str(v).strip()
    return s[:-2] if re.fullmatch(r"\d+\.0", s) else s


def parse_sets(s: str) -> float | None:
    """'3' -> 3, '3-4' -> 3.5, '2+1' -> 3, '3 sets' -> 3, '' -> None."""
    s = s.lower().replace("sets", "").replace("set", "").strip()
    if not s:
        return None
    if m := re.fullmatch(r"(\d+(?:\.\d+)?)\s*(?:-|–|to)\s*(\d+(?:\.\d+)?)", s):
        return (float(m.group(1)) + float(m.group(2))) / 2
    if re.fullmatch(r"\d+(?:\s*\+\s*\d+)+", s):
        return float(sum(int(x) for x in s.split("+")))
    if m := re.fullmatch(r"(\d+(?:\.\d+)?)", s):
        return float(m.group(1))
    if m := re.match(r"(\d+)\s*x", s):          # '3x8' typed into the sets column
        return float(m.group(1))
    return None


def parse_muscles(s: str) -> dict[str, float]:
    """'chest, triceps:0.5, front delts 0.5' -> {'chest': 1, 'triceps': 0.5, 'front delts': 0.5}."""
    out: dict[str, float] = {}
    for part in re.split(r"[,;/]+", s):
        part = part.strip()
        if not part:
            continue
        w = 1.0
        if m := re.fullmatch(r"(.+?)\s*(?::|\s|x|\*|@)\s*(\d*\.?\d+)", part):
            part, w = m.group(1).strip(), float(m.group(2))
        name = re.sub(r"\s+", " ", part.lower())
        if name:
            out[name] = w
    return out


def normalize_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Rename recognised headers, fold unknown columns into Notes."""
    warnings = []
    rename, extras = {}, []
    for c in df.columns:
        key = re.sub(r"\s+", " ", str(c).strip().lower())
        if key in _ALIASES and _ALIASES[key] not in rename.values():
            rename[c] = _ALIASES[key]
        elif str(c).startswith("Unnamed"):
            continue
        else:
            extras.append(c)
    df = df.rename(columns=rename)
    if "Exercise" not in df.columns:
        raise ValueError("Couldn't find an Exercise column. Use the template headers: " + ", ".join(COLUMNS))
    for c in COLUMNS:
        if c not in df.columns:
            df[c] = ""
    if extras:
        warnings.append("Extra columns added to Notes: " + ", ".join(map(str, extras)))
        notes = df["Notes"].map(_clean)
        for c in extras:
            notes = notes + df[c].map(lambda v, c=c: f"; {c}: {_clean(v)}" if _clean(v) else "")
        df["Notes"] = notes.str.lstrip("; ")
    return df[COLUMNS], warnings


def from_dataframe(df: pd.DataFrame, goal="Unsure", level="Unsure", progression="", other_notes="") -> StructuredProgram:
    df, warnings = normalize_columns(df)
    rows: list[Row] = []
    day = "Day 1"
    for i, rec in enumerate(df.to_dict("records"), start=1):
        ex = _clean(rec["Exercise"])
        d = _clean(rec["Day"])
        if d:
            day = d                         # blank Day = same session as the row above
        if not ex:
            continue
        sets_raw = _clean(rec["Sets"])
        sets = parse_sets(sets_raw)
        if sets is None:
            warnings.append(f"Row {i} ({ex}): couldn't read sets '{sets_raw}', so it isn't counted in weekly sets.")
        rows.append(Row(day=day, exercise=ex, sets=sets, sets_raw=sets_raw or "?", reps=_clean(rec["Reps"]),
                        effort=_clean(rec["Effort"]), rest=_clean(rec["Rest"]),
                        muscles=parse_muscles(_clean(rec["Muscles"])), notes=_clean(rec["Notes"])))
    if not rows:
        raise ValueError("The program has no exercises.")
    tagged = sum(bool(r.muscles) for r in rows)
    if 0 < tagged < len(rows):
        warnings.append(f"{len(rows) - tagged} of {len(rows)} rows have no Muscles tag, so the model will "
                        "estimate per-muscle volume instead of using your tags.")
    return StructuredProgram(rows, goal, level, progression, other_notes, warnings)


def read_table(data: bytes, filename: str) -> pd.DataFrame:
    """Read an uploaded CSV/TSV/Excel file into a DataFrame of strings."""
    name = filename.lower()
    if name.endswith((".xlsx", ".xlsm", ".xls")):
        return pd.read_excel(io.BytesIO(data), dtype=str)          # first sheet
    text = data.decode("utf-8-sig", errors="replace")
    return pd.read_csv(io.StringIO(text), sep=None, engine="python", dtype=str)  # sniffs , ; or tab


def load_file(path: str, **kw) -> StructuredProgram:
    with open(path, "rb") as f:
        return from_dataframe(read_table(f.read(), path), **kw)


def template_dataframe() -> pd.DataFrame:
    return pd.DataFrame([
        ["Mon Upper", "Bench press", "3", "6-8", "2 RIR", "3 min", "chest, triceps:0.5, front delts:0.5", ""],
        ["", "Chest-supported row", "3", "8-10", "1-2 RIR", "2 min", "upper back, lats, biceps:0.5", ""],
        ["", "Lateral raise", "3", "12-15", "0-1 RIR", "90 s", "side delts", ""],
        ["Tue Lower", "Back squat", "3", "5-7", "RPE 8", "3 min", "quads, glutes", ""],
        ["", "Romanian deadlift", "3", "8-10", "2 RIR", "2-3 min", "hamstrings, glutes:0.5", ""],
        ["", "Standing calf raise", "4", "10-15", "0-1 RIR", "90 s", "calves", ""],
    ], columns=COLUMNS)
