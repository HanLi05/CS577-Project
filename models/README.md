# Golf prediction models

The default study uses **2015–2025 prediction interviews** and **2013–2025 scoring
history**. All seven [active recipes](configs/README.md) use the same frozen
11,874-example, 300-event snapshot and validation-only evaluation. Select any
years without copying configs, rebuilding embeddings, or changing event splits.

For measured results, see [the expanded report](../reports/history_2025.md).
[Historical reproduction](HISTORICAL.md) preserves earlier commands and recipes.

## Setup

Run from the repository root with Python 3.12:

```bash
uv sync --python 3.12 --extra models --extra dev --locked
```

Raw data, prepared snapshots, embeddings, and fitted runs live locally and are
ignored by Git. If the default snapshot and both caches already exist, proceed
to training. For a fresh checkout, use the preparation steps below first.

## Train and select years

```bash
# Default: all years 2015–2025, current statistics plus player history.
uv run --extra models python -m models.train --config models/configs/regression.json

# An arbitrary selection, including nonconsecutive years.
uv run --extra models python -m models.train --config models/configs/regression.json \
  --years 2015 2018 2022 2025

# A single year.
uv run --extra models python -m models.train --config models/configs/classification.json \
  --years 2019

# Inclusive range; either endpoint can be omitted (defaults: 2015 and 2025).
uv run --extra models python -m models.train --config models/configs/regression.json \
  --start-year 2017 --end-year 2023
```

Use `--years YEAR [YEAR ...]` **or** `--start-year` / `--end-year`, never both.
Lists are sorted and deduplicated. CLI selections replace the config selection.
Unavailable years, invalid ranges, and selections with no remaining training or
validation examples fail explicitly. The supplied snapshot supports 2015–2025.
Custom snapshots can support other years; set their paths with `--data` and
`--embeddings` and select their years explicitly. The active recipes also supply
the built-in tournament policy, which must cover every event in the snapshot,
even in `all` mode. For additional events, supply a covering policy with
`--tournament-exclusions`, or use a custom config without `tournament_exclusions`
when running in `all` mode.

Selection applies to prediction examples in **both training and validation**.
The split remains random and grouped by tournament-year, not chronological.
A year toggle does not create a new split or a future-year holdout. Test rows
remain outside all active fits, predictions, and exported labels.

Earlier scoring history stays available under the existing past-only policy.
For example, `--years 2022 2025` can use eligible scoring history before those
years; it does not restrict the history source to 2022 and 2025. Event splits,
history features, and embedding positions stay fixed in the source snapshot.

## Models and comparison options

| Recipe in `models/configs/` | What it fits |
|---|---|
| `regression.json` | Statistics, answer/Q&A TF-IDF, frozen MiniLM, and combined Ridge models |
| `classification.json` | The same representations for improvement classification |
| `attention_regression.json` | Frozen segments with mean pooling and learned attention, three seeds |
| `attention_classification.json` | The same pooling comparison for improvement classification |
| `control_relative.json` | Retrospective completed-round field-relative score |
| `control_strokes.json` | Retrospective completed-round raw strokes |
| `control_shuffled.json` | Completed-round negative control with shuffled training Q&A |

Regression predicts the next round's strokes minus the full-field mean and
selects Ridge regularization using validation MAE. Classification uses post-round
interviews: the label is whether the next field-relative score improves on the
completed round (ties are not improvement). It selects logistic regularization
and thresholds using validation macro-F1, with the existing tie-breaks.

### Historical player statistics

The four predictive recipes default to `current_history`. Switch the numeric
features with `--statistics-feature-set current`, `history`, or `current_history`:

```bash
uv run --extra models python -m models.train --config models/configs/regression.json \
  --years 2015 2018 2022 2025 --statistics-feature-set current
```

History contains last-8 and last-50 mean field-relative scores, sample standard
deviation over up to 50 rounds, available prior-round count, and missingness
flags. Events must finish strictly before the earlier of the interview date and
current event start. Current-event rounds and every validation/test source event
are excluded. Zero-history examples remain; imputation and scaling fit training
rows only. Counts describe the selected corpus, not complete career histories.

### Tournament scheduling screen

`--tournament-filter all` is the default. `screened` removes events flagged by
[data/decisions/pga_tournament_exclusions.csv](../data/decisions/pga_tournament_exclusions.csv):

```bash
uv run --extra models python -m models.train --config models/configs/classification.json \
  --years 2017 2019 2024 --tournament-filter screened
```

The screen intersects the year selection. It changes the prediction cohort, not
its fixed scoring-history reference pool. `--tournament-exclusions PATH` selects
a different supplied policy; malformed or incomplete policies fail explicitly.
These flags are a scheduling heuristic, not a verified interview-label audit.
See [the policy methodology](../data/decisions/pga_tournament_exclusions_methodology.md).

### Matched language-method comparisons

The broad linear recipes include statistics-only, language-only, and combined
models; separate numeric/text configs are unnecessary. TF-IDF vocabulary/IDF,
numeric imputation/scaling, and optional embedding scaling fit training rows only.

Attention recipes compare mean pooling and learned attention with seeds 42, 43,
and 44. Use `--representation answers` (default) or `--representation qa`:

```bash
uv run --extra models python -m models.train --config models/configs/attention_regression.json \
  --years 2016 2019 2023 --representation qa --tournament-filter screened
```

MiniLM stays frozen. Its encoder revision, model architecture, learning rate,
early stopping, and search grids are unchanged. The controls are retrospective
and do not demonstrate next-round prediction.

## Outputs, evaluation, and blending

Active recipes derive paths from years and experiment choices, for example:

```text
outputs/runs/2015_2025/regression_current_history_all/
outputs/runs/2015+2018+2022+2025/regression_current_history_all/
outputs/runs/2017_2023/attention_regression_qa_current_history_screened/
```

An underscore joins endpoints of a contiguous range; `+` joins a nonconsecutive
selection. Use `--output outputs/runs/my_rerun` for a custom name or repeat run.
Existing run directories are never overwritten. Custom data/policy paths do not
change the automatic run name; use an explicit output name for those comparisons.

Each run saves its resolved config and hashes, fitted models, predictions,
metrics, and `REPORT.md`. `year_selection.csv` records all snapshot events,
year selection, and the number of examples actually included after screening,
task, and split restrictions. `tournament_screening.csv` separately audits the
screen across the full snapshot **before** year/task/split restrictions. Neither
audit exports held-out outcome labels. Neural runs also save weights and history.

```bash
uv run --extra models python -m models.evaluate \
  outputs/runs/2015_2025/regression_current_history_all

uv run --extra models python -m models.blend \
  --statistics-run outputs/runs/2015_2025/regression_current_history_all \
  --text-run outputs/runs/2015_2025/regression_current_history_all \
  --text-model tfidf_qa --output outputs/runs/2015_2025/regression_blend
```

Blend inputs must contain identical IDs, labels, and splits. Weights and
classification thresholds are selected on validation only. Compare text against
statistics on the same selected cohort. Absolute metrics across different year
selections also reflect changing evaluation populations.

## Data and frozen splits

### Expansion through 2025

First produce `data/processed/dataset.parquet` and `scores.parquet` using the
[root collection workflow](../README.md#running-the-pipeline), or obtain the exact
frozen inputs. Collection can take hours. Then, for a fresh output location:

```bash
# Preparation defaults to prediction years 2015–2025.
# The committed assignments reproduce the expanded study's event splits.
uv run --extra models python -m models.dataset \
  --preserve-splits data/decisions/prediction_event_splits_2015_2025.csv \
  --output outputs/datasets/2015_2025_history_base

# Source defaults are 2013–2025, including the two-year warm-up.
# Fetches missing annual source files; add --offline if already cached.
uv run --extra models python -m models.history_sources \
  --events data/decisions/history_events_2013_2025.csv \
  --output outputs/history/2013_2025_v1

uv run --extra models python -m models.history \
  --snapshot outputs/datasets/2015_2025_history_base \
  --history outputs/history/2013_2025_v1 \
  --output outputs/datasets/2015_2025_history_v1

for representation in answers qa; do
  uv run --extra models python -m models.text_encoder \
    --data outputs/datasets/2015_2025_history_v1 \
    --representation "$representation" \
    --output outputs/embeddings/2015_2025_history_v1
done
```

Do not rebuild over existing directories. If rebuilding inputs, use fresh names
and override `--data` / `--embeddings` in training. The builder checks that every
preserved event still exists; a changed collection requires review rather than
silently dropping saved split assignments. Omitting `--preserve-splits` creates
a different random experiment. Use training-time year selection on the full
snapshot to narrow the study without rebuilding or changing splits.

The builder excludes unapproved/flagged formats, requires complete target and
current-round history, and keeps the lowest interview ID per player/event/round.
The split is approximately 80/10/10 by event count. The expanded snapshot preserves
all old event assignments and adds the new events; it is not a new untouched test.

The source policy includes only eligible complete full-field regulation rounds.
Unknown course/format/date evidence stays excluded or pending. The 2018 HSBC
local-date correction is retained. Provider-final metadata does not constitute
an exhaustive weather or interview-timing audit. The enriched snapshot's manifest
and cache hashes bind data to history features and embeddings.

## Historical reproduction

[Archived configs](configs/archive/README.md) retain the exact original recipe
contents and paths for the 2015–2020 and expanded published runs. See
[HISTORICAL.md](HISTORICAL.md) for their full commands. The active `--end-year 2020`
option creates a new comparison on the selected expanded-snapshot rows; use the
archived config and exact frozen inputs when reproducing a historical result.
Some old baseline recipes evaluate the previously explored test split. The
active recipes all set `development_only=true`.

## Audit, code map, and tests

```bash
uv run --extra models python -m models.audit \
  --data outputs/datasets/2015_2025_history_v1 --output outputs/audits/2015_2025

uv run --locked --extra models --extra dev pytest -q
```

The audit creates a blind timing/parser worksheet and heuristic flags; it does
not correct labels. Known schedule-based interview-round errors remain. Validation
is reused for model selection, so these experiments do not establish final
independent generalization. See [the report index](../reports/README.md).

| Module | Responsibility |
|---|---|
| `dataset.py` | Targets, saved splits, snapshot validation, shared task preparation |
| `years.py` | Prediction-year validation, masking, output labels, selection audit |
| `history_sources.py`, `history_policy.py`, `history.py` | Scoring corpus, source policy, past-only features |
| `screening.py` | Tournament policy, selection, provenance audit |
| `features.py`, `text_encoder.py` | Training-fitted features and frozen embedding caches |
| `train.py`, `linear.py` | Config/CLI resolution and linear fitting |
| `attention.py`, `training.py` | Frozen-segment neural models and training |
| `evaluate.py`, `blend.py`, `audit.py` | Metrics, fusion, and data-quality review |
