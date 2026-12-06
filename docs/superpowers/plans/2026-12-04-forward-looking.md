# Forward-looking segments implementation plan

> **For agentic workers:** Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Add the proposal's third text representation (forward-looking
statements), its blind manual check, and the experiment 6 comparisons.

**Architecture:** A versioned regex lexicon tags usable segments. Subsets are
masks over the cached per-segment MiniLM vectors and the joined TF-IDF text, so
no re-encoding is needed. `name@subset` model names extend the existing linear
recipes.

**Tech stack:** Existing Python 3.12, pandas, scikit-learn, and frozen MiniLM caches.

**Spec:** `docs/superpowers/specs/2026-12-04-forward-looking-design.md`

## Global constraints

- Tags never read labels, scores or splits. The manual sample uses training rows only.
- Freeze the lexicon before model comparisons. Revisions use only the annotation
  sample and become a new version file.
- Keep empty subsets with an explicit indicator. Never drop them.
- Development-only (validation) evaluation, as in the 2025 study.

## Review focus

- Masks must align with the encoder's usable-segment order (non-empty answers).
- Shuffle controls must move segment vectors together with text.
- Full-interview models must be unchanged when subset models are added to a run.
- The blind export must not reveal predicted tags.

## Task 1: Tagging and subsets

- [x] Lexicon `data/decisions/forward_lexicon_v1.json` with the five proposal categories.
- [x] `models/forward.py`: normalization, tagging, `forward` / `nonforward` /
  `random_matched` / `minus_<category>` masks, and subset means over cached vectors.
- [x] Spot-check obvious false positives (back nine, rest of the round) before freezing.

## Task 2: Linear integration

- [x] `features.text_variants(masks=...)` and `@subset` parsing in `build_features`,
  with a `subset_empty` indicator.
- [x] `train_linear` loads per-segment vectors, shuffles, tags, and records lexicon
  hash and training coverage. `main` validates subsets before creating a run.
- [x] Recipes `forward_regression.json` and `forward_classification.json`.
- [x] Tests: `tests/modeling/test_forward.py`. Full suite passes.

## Task 3: Manual validation (needs the rebuilt snapshot)

- [x] `python -m models.forward summary --data <snapshot>`: record coverage.
- [x] `python -m models.forward sample --data <snapshot> --output outputs/audits/forward_v1`.
- [x] Annotate `annotate_me.csv` blind, then run `python -m models.forward score outputs/audits/forward_v1`.
- [x] Record precision/recall in the report. Freeze v1, or save v2 and re-sample.

## Task 4: Experiment 6 runs and report

- [x] Run both forward recipes, in `all` mode, plus `screened` if time allows.
- [ ] (Skipped; experiment 7 already covers it in player_shuffle.md) Optionally rerun with `--shuffle-scope event_round` (several seeds) for experiment 7 on subsets.
- [x] Write `reports/forward_looking.md`: coverage, manual accuracy, full vs. forward
  vs. non-forward vs. random-matched, category ablations, and limitations.
- [x] Link it from `reports/README.md`.
