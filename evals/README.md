# Answer quality evals

28 lifting questions with expert answer keys, run through the evidence answerer and scored.
Use it to check whether a change (new corpus, better study typing, hybrid search, a prompt
tweak) actually makes answers better.

> **The answer keys are drafts.** Claude wrote them from memory of the literature. Review each
> item in `questions.yaml`, fix anything you'd answer differently, and set `status: reviewed`.
> Reports flag any run that still includes drafts.

## Run it (on your Mac)

Needs an index (`python ingest.py`) and `ANTHROPIC_API_KEY`, same as the app.

```bash
pip install -r requirements.txt
python -m evals.run --limit 3 --no-judge         # smoke test, no grading calls
python -m evals.run                              # full run: 28 answers + 56 judge calls
python -m evals.run --ids failure-hypertrophy,rep-tempo
python -m evals.run --answers evals/results/<run>/answers.jsonl   # re-grade saved answers
```

Each run writes `answers.jsonl`, `scores.jsonl` and `report.md` to `evals/results/<UTC time>/`
(gitignored; commit a run's `report.md` if you want a baseline to compare against).
A full run makes 28 answer calls and 56 grading calls on the app's model at high/medium effort,
so expect it to take a while and cost a few dollars; `--judge-model` can point grading at a
cheaper model.

## What gets scored

| Metric | How | Notes |
|---|---|---|
| **Correctness** | Claude grades the answer against `expected_conclusion`, `key_points` and `must_not_claim`: correct 1, partially correct 0.5, incorrect or declined 0. Asserting any `must_not_claim` caps the score at 0.5. | For the two negative controls, declining is the correct answer. |
| **Grounding** | Every cited span is checked against the exact passages it cites: supported 1, partial 0.5, unsupported 0. | Catches citations that are attached but don't back the claim, and overgeneralising from untrained subjects. |
| **Citation coverage** | Mechanical: share of the Bottom line and findings text that carries a citation. Caveats and the rating section are excluded. | Low coverage means the answer is making claims without sources. |
| **Evidence rating** | The answer's Strong/Moderate/Limited/Insufficient vs `expected_strength`: match 1, one step off 0.5. | Several items accept two ratings. |
| **Key studies retrieved / cited** | Whether papers in `key_studies` (first author + year) were among the sources, and whether they were cited. | Diagnostic only, not in the composite. Many key papers are paywalled, so a miss can mean "not in the open-access corpus" rather than bad retrieval. |

Composite = 50% correctness + 30% grounding + 20% rating (weights in `scoring.py`).

Reading a low score: if key studies weren't retrieved, look at the corpus or retrieval first.
If they were retrieved but correctness is low, look at the prompt. If grounding is low,
the model is stretching what its citations say.

## Editing questions

Each item in `questions.yaml` has: `question`, `expected_conclusion`, `key_points` (what a good
answer must say), `must_not_claim` (red flags), `expected_strength` (one or more acceptable
ratings), `key_studies`, an optional `review_note` with what Claude was least sure about, and
`status`. `pytest tests/test_evals.py` checks the file is valid. Use `--reviewed-only` to score
only the items you've signed off.

The expected ratings assume the key studies are in the index. If the open-access corpus doesn't
contain them, a lower rating can be the honest answer; the retrieval columns show when that's
the case.
