# Modeling guide

Run commands from the repository root after [installing the environment](../README.md#setup-and-first-run).
The thirteen [active configs](configs/README.md) default to **2015–2025**, the expanded
snapshot, and validation-only evaluation. [Results](../reports/README.md) and
[historical reproduction](HISTORICAL.md) are documented separately.

## Prepare data

Skip this section if the frozen snapshot and both embedding caches already exist.
Otherwise, first run the [collection pipeline](../README.md#running-the-pipeline)
to produce `data/processed/dataset.parquet` and `scores.parquet`.

```bash
# Build the prediction cohort using the committed event assignments.
uv run --extra models python -m models.dataset \
  --preserve-splits data/decisions/prediction_event_splits_2015_2025.csv \
  --output outputs/datasets/2015_2025_history_base

# Build scoring history, including the 2013–2014 warm-up.
# Add --offline if the annual source files are already cached.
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

These commands use default year ranges of 2015–2025 for predictions and 2013–2025
for history. The first encoding run downloads the frozen MiniLM model.
Encoding uses a CUDA GPU when torch can see one (`--device cpu` forces CPU); the
cache metadata records the device.

Snapshots and caches cannot be overwritten. Rebuild into fresh directories and
pass `--data PATH` / `--embeddings PATH` when training. Omitting `--preserve-splits`
creates a different random experiment; missing preserved events cause an error.
Use training-time year selection to narrow the existing cohort without rebuilding.

## Train and select years

```bash
# All years, using current statistics plus player history.
uv run --extra models python -m models.train --config models/configs/regression.json

# Nonconsecutive years; a single year is also valid.
uv run --extra models python -m models.train --config models/configs/regression.json \
  --years 2015 2018 2022 2025

# Inclusive range.
uv run --extra models python -m models.train --config models/configs/classification.json \
  --start-year 2017 --end-year 2023
```

Use `--years YEAR [YEAR ...]` **or** a range, never both. Omitted range endpoints
are 2015 and 2025. Lists are sorted and deduplicated; CLI selections replace
configured years. Unavailable years and empty training/validation subsets fail.

Selection applies to both training and validation examples. It preserves the
random event-grouped split and does not create a chronological holdout. Earlier
scoring history remains available under the past-only rules. Test examples are
excluded from active fits, predictions, and exported outcome labels.

## Experiment options

| Option | Values / default |
|---|---|
| `--statistics-feature-set` | `current`, `history`, `current_history` (predictive recipe default); `none` = language-only neural model |
| `--tournament-filter` | `all` (default), `screened` |
| `--representation` | `answers` (default), `qa`; attention and fine-tuning recipes only |
| `--output` | Fresh run directory; otherwise derived from the selected options |
| `--data`, `--embeddings` | Override snapshot and matching cache directories |
| `--tournament-exclusions` | Override the supplied tournament-policy CSV |
| `--shuffle-scope` | `none` (default), `training`, `event_round`; language controls below |
| `--shuffle-seed` | Shuffle seed (default 42); requires a scope |
| `--device` | Neural recipes: `auto` (default, CUDA when available), `cpu`, `cuda`, `cuda:N` |

For example, compare Q&A pooling methods on screened events in three years:

```bash
uv run --extra models python -m models.train --config models/configs/attention_regression.json \
  --years 2016 2019 2023 --representation qa --tournament-filter screened
```

### Player-specific language control (proposal experiment 7)

`--shuffle-scope event_round` gives every interview's statistics and label another
player's interview from the **same event and completed round** (round 0 is the
pre-tournament stage). It applies to training and validation rows alike, works with
linear and attention recipes, and never moves text across splits. Every row in a
group of two or more receives someone else's text; singleton groups keep their own
and are counted in `metadata.json` (`language_shuffle`) and `REPORT.md`. Statistics-only
predictions are unchanged, which serves as a check. If a language model's gain over
statistics survives this shuffle, it reflects shared tournament conditions rather than
the individual player. Repeat over several seeds:

```bash
for seed in 1 2 3 4 5; do
  uv run --extra models python -m models.train --config models/configs/regression.json \
    --shuffle-scope event_round --shuffle-seed "$seed"
done
```

Shuffled runs append `_shuffle_<scope>_s<seed>` to the derived output path. The older
`training` scope (used by `control_shuffled.json`) permutes training text only.

Regression predicts next-round strokes minus the full-field mean and selects
regularization using validation MAE. Classification predicts improvement from
the completed round on post-round interviews; ties are not improvement. It selects
regularization and thresholds using validation macro-F1, with the existing tie-breaks.
The completed-round controls are retrospective diagnostics.

Linear recipes include statistics-only, language-only, and combined models.
Attention recipes compare mean pooling and learned attention over frozen MiniLM
segments at seeds 42, 43, and 44. All imputation, scaling, and TF-IDF fitting use
training rows only.

### Forward-looking segments (proposal experiment 6)

`models/forward.py` tags each usable question/answer segment with the proposal's
categories using the versioned regex lexicon
[`forward_lexicon_v1.json`](../data/decisions/forward_lexicon_v1.json):
`confidence`, `physical_condition`, `preparation`, `strategy`, `upcoming_rounds`.
Tags never use labels, scores or splits. Append `@subset` to a linear model name to
use only some segments, for example `tfidf_qa@forward` or
`combined_bert_answers@minus_strategy`:

| Subset | Segments kept |
|---|---|
| `forward` / `nonforward` | Any category matched / none matched |
| `random_matched` | Seeded random segments, same count as `forward` (length control) |
| `minus_<category>` | Everything except that category (ablation) |

MiniLM subsets average the cached per-segment vectors, so no re-encoding is needed.
Interviews with no retained segment keep a zero language vector plus a
`subset_empty` indicator. Runs record the lexicon hash and training coverage.

```bash
# Coverage, then a blind manual check (annotate before opening the key).
uv run --extra models python -m models.forward summary --data outputs/datasets/2015_2025_history_v1
uv run --extra models python -m models.forward sample \
  --data outputs/datasets/2015_2025_history_v1 --output outputs/audits/forward_v1
uv run --extra models python -m models.forward annotate outputs/audits/forward_v1   # interactive, resumable
uv run --extra models python -m models.forward score outputs/audits/forward_v1

uv run --extra models python -m models.train --config models/configs/forward_regression.json
uv run --extra models python -m models.train --config models/configs/forward_classification.json
```

The sample contains training-split segments only. Fill each category column in
`annotate_me.csv` with 1 or 0; `predicted_key.csv` holds the lexicon's tags. Revise
the lexicon only against this sample, never against model metrics, and save
revisions as a new version file.

v1 was scored on the sample and frozen unchanged; results are in
[reports/forward_looking.md](../reports/forward_looking.md).

### Neural tuning and language-only MLPs

The proposal tunes learning rate, regularization, dropout and hidden size on
validation data. `models.tune` runs a grid of ordinary `models.train` trials for a
neural recipe and writes `trials.csv` and `selected_config.json`. The selected
setting comes from the best mean validation MAE or macro-F1 over the tuning seeds,
and the selected config uses the full seed list:

```bash
uv run --extra models python -m models.tune --config models/configs/attention_regression.json \
  --grid models/configs/grids/mlp_grid.json --output outputs/tuning/mlp_regression
```

Grid keys are dotted config paths, for example `training.learning_rate` or
`architecture.hidden` (the MLP head's hidden width, default 32). Tuning refuses
recipes that are not development-only. `--statistics-feature-set none` trains the
same neural model on language alone, for experiment 1's statistics-only /
language-only / combined comparison.

### Interpretability (validation only)

```bash
# Learned attention weight per segment, by forward-looking category (1.0 = uniform).
uv run --extra models python -m models.interpret weights RUN --output outputs/interpret/weights
# Residuals by stage, round, history and current score, plus the largest errors.
uv run --extra models python -m models.interpret residuals RUN --model combined_tfidf_qa --output outputs/interpret/residuals
# Top TF-IDF coefficients of a linear text model.
uv run --extra models python -m models.interpret coefficients RUN --model tfidf_qa --output outputs/interpret/coef
```

Each command refuses runs that are not development-only, and writes CSV tables plus `summary.md`.

### Fine-tuned encoder (proposal experiment 5)

`finetune_regression.json` and `finetune_classification.json` (`kind: "finetune"`)
train MiniLM end to end with the mean-pooling head and the same statistics
features. `train_layers` lists the conditions to compare: `0` (frozen, head only)
and `2` (top two of six transformer layers fine-tuned). Every condition uses the
same inputs: the first 16 usable segments per interview, each truncated to 128
tokens, encoded with MiniLM's own mean pooling and normalization. They also share
the same seeds (42–44), optimizer (encoder 2e-5, head 3e-4, AdamW, warmup) and
validation early stopping. Only encoder gradients differ.

```bash
uv run --extra models python -m models.train --config models/configs/finetune_regression.json
uv run --extra models python -m models.train --config models/configs/finetune_classification.json
```

A CUDA GPU is strongly recommended. One fine-tuning epoch takes about 36 s on an
RTX 3070, and the regression recipe takes roughly 30–45 minutes. Runs record
device, wall time, best epochs, trainable parameter counts and truncation
coverage. Checkpoints (`<condition>_<seed>.pt`) store only trainable parameters.
Language shuffles are rejected for these recipes. Because inputs are truncated,
compare fine-tuned runs with their own `frozen` condition, not with cached-vector
`mean_pool` runs.

The [three-seed per-task results](../reports/finetune.md) above are separate from
the [joint-target pilot](../reports/interview_language_followup.md#supervised-minilm-fine-tuning).
The pilot uses one seed, two epochs, the first 64 tokens of concatenated answers,
a two-output linear head and fine-tuning of the final encoder layer. Its original
implementation is preserved in `models/finetune_joint.py`:

```bash
uv run --extra models python -m models.finetune_joint \
  --data outputs/datasets/2015_2025_history_v1 \
  --encoder /path/to/local/all-MiniLM-L6-v2-snapshot \
  --output outputs/runs/2015_2025/finetune_joint_all \
  --tournament-filter all
```

The encoder path must contain a local model and tokenizer; the published pilot
used revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Use a fresh output
directory. The original `python -m models.finetune` command remains an alias for
this standalone pilot; config-driven experiments use `models.train` as above.
The pilot and per-task studies have different inputs and training schedules, so
compare frozen and fine-tuned conditions within each study.

### Historical player statistics

History includes last-8 and last-50 mean field-relative scores, sample standard
deviation over up to 50 rounds, available-round count, and missingness flags.
Source events must finish before the earlier of interview date and current event
start. Current-event rounds and every validation/test source event are excluded.
Zero-history examples remain. Counts describe the selected corpus, not a complete
career. The [source report](../reports/history_2025.md#scoring-history-coverage)
documents coverage and policy limitations.

Screening intersects the year selection but leaves the fixed history features
unchanged. The [supplied policy](../data/decisions/pga_tournament_exclusions_methodology.md)
is a scheduling heuristic, not verified label cleaning. It must cover the full
snapshot even in `all` mode. For custom snapshots with additional events, supply
a covering policy, or use a custom config without `tournament_exclusions` in
`all` mode. Select custom years explicitly.

### Final held-out test (run once)

The selected models are frozen in `models/configs/final/` before any test output
([spec](../docs/superpowers/specs/2026-12-06-final-test-design.md)):

```bash
uv run --extra models python -m models.final_test freeze      # once; writes FREEZE.json (done 2026-12-06)
uv run --extra models python -m models.final_test run         # trains each frozen config once
uv run --extra models python -m models.final_test summarize   # outputs/final_test/summary.{json,md}
```

`run` refuses any config whose hash changed and never repeats a completed config.
`outputs/final_test/LOCK.json` records each config's status. Existing
`predictions.csv` also blocks a rerun, so test results cannot be regenerated after
inspection. `summarize` reports all 30 test events and the 12 never-inspected
2021–2024 events. It gives 95% event-bootstrap intervals for each model and for
the pre-registered paired comparisons. Neural results are the mean ± SD over seeds.

The experiment 5 frozen and fine-tuned MiniLM checkpoints are scored on the same test
rows by `models.finetune_test`, after the two `finetune_*` runs and the final test:

```bash
uv run --extra models python -m models.finetune_test   # outputs/final_test/finetune/summary.{json,md}
```

It loads each saved checkpoint without retraining and first checks that the recomputed
validation predictions match the saved run.

## Outputs, evaluation, and blending

Default paths distinguish ranges, sparse selections, and experiment choices:

```text
outputs/runs/2015_2025/regression_current_history_all/
outputs/runs/2015+2018+2022+2025/regression_current_history_all/
outputs/runs/2017_2023/attention_regression_qa_current_history_screened/
```

Use `--output PATH` for repeat runs or comparisons with custom data/policies;
those custom paths do not alter the automatic run name.

| Run artifact | Contents |
|---|---|
| `config.json`, `metadata.json` | Resolved settings, input hashes, selection counts, tuning, metrics |
| `predictions.csv`, `models.pkl`, `REPORT.md` | Predictions, fitted models, result summary |
| `year_selection.csv` | Event years and final counts after year, screen, task, and split restrictions |
| `tournament_screening.csv` | Screening decisions across the full snapshot, before other restrictions |
| Neural artifacts | Model weights and training histories |

```bash
uv run --extra models python -m models.evaluate \
  outputs/runs/2015_2025/regression_current_history_all

uv run --extra models python -m models.blend \
  --statistics-run outputs/runs/2015_2025/regression_current_history_all \
  --text-run outputs/runs/2015_2025/regression_current_history_all \
  --text-model tfidf_qa --output outputs/runs/2015_2025/regression_blend
```

Blend inputs must have identical IDs, labels, and splits. Weights and thresholds
are selected on validation. Compare feature sets on the same cohort; differences
across year selections also reflect different evaluation populations.

## Analyze saved attention models

The fixed-model ablation study checks whether highly weighted answers influence
predictions and help or hurt their accuracy. It reuses saved answers-only regression
models with current-plus-history statistics, all events, and seeds 42, 43, 44:

```bash
uv run --locked --extra models python -m models.ablation \
  --run outputs/runs/2025/history_attention_regression_answers_extended_all_v1 \
  --output outputs/analyses/attention_ablation_regression_answers_v1
```

The command verifies source hashes and reproduces saved validation predictions
before masking answers at their original positions. It compares highest/lowest
attention with 20 random and approximate length-matched random deletions, applying
the same masks to the mean-pooling model. Singleton interviews remain unchanged.
No fitting, encoder downloads or test inference occurs. Inputs must be trusted
local training artifacts because the fitted preprocessing is stored in a pickle.

Use a new output directory for every run. The output contains predictions, pooling
weights, descriptive paired-event intervals, reproducible qualitative cases and
a manifest of hashes. Generated case notes are a review worksheet; see the
[measured findings and reviewed cases](../reports/attention_ablation.md) for this
study's interpretation and limitations.

## Development

| Module | Responsibility |
|---|---|
| `dataset.py`, `years.py` | Targets, saved splits, snapshot loading, year selection |
| `history_sources.py`, `history_policy.py`, `history.py` | Source corpus, policy, past-only features |
| `screening.py` | Tournament selection and provenance audit |
| `features.py`, `text_encoder.py` | Training-fitted features and frozen embeddings |
| `forward.py` | Forward-looking segment tags, subsets, blind manual check |
| `finetune.py` | Frozen vs. fine-tuned MiniLM with the mean-pooling head |
| `tune.py`, `interpret.py` | Validation grid search; attention weights, residuals, coefficients |
| `device.py` | CPU/CUDA selection for neural training and encoding |
| `train.py`, `linear.py` | CLI/config resolution and linear fitting |
| `attention.py`, `training.py` | Neural models and shared training loop |
| `evaluate.py`, `blend.py`, `audit.py` | Metrics, fusion, data-quality review |

Run the [full test suite](../README.md#tests-and-interpretation) after code changes.
For a blind timing/parser worksheet:

```bash
uv run --extra models python -m models.audit \
  --data outputs/datasets/2015_2025_history_v1 --output outputs/audits/2015_2025
```

This audit does not correct labels. Known timing errors and reused validation
limit the research conclusions; see the [experiment index](../reports/README.md).
