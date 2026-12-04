# Historical experiment reproduction

These commands preserve the earlier workflows. Start with [the active modeling README](README.md) for the default 2015–2025 study and arbitrary year selection. Archived recipes retain their original data paths and evaluation behavior; older baseline recipes can report test results. Use fresh output paths for reruns.

A single modeling package for the existing interview collection pipeline. Run commands from the repository root. The collector remains in `src/golf_matching/`; modeling never edits its decision worksheets.

For an experiment-by-experiment index, run commands, and report/output locations,
see [reports/README.md](../reports/README.md).

## Setup

Use Python 3.12. Install the core, model and test dependencies:

```bash
uv sync --python 3.12 --extra models --extra dev --locked
```

The lockfile pins resolved dependencies; the model extra bounds scikit-learn, PyTorch, SentenceTransformers and Transformers to the tested API families. Historical experiments used the machine's existing environment; the summary records those results separately from new runs.

## Data and frozen splits

First follow the collection workflow in the root README to produce `data/processed/dataset.parquet` and `scores.parquet`. Raw/processed files are generated locally and are not committed. The first collection can take hours.

Create a versioned prediction snapshot:

```bash
uv run --extra models python -m models.dataset \
  --start-year 2015 --end-year 2020 \
  --output outputs/datasets/2015_2020
```

The builder excludes flagged/unapproved formats using `data/decisions/pga_events.csv`, requires complete current history and next-round targets, and keeps one interview per player/event/round (lowest interview ID). Full-field means include golfers without interviews. Pre-tournament interviews predict round 1; post-round 1–3 interviews predict the next round. No future outcomes enter features.

The split is **random 80/10/10 grouped by tournament-year**, seed 42, approximately by event count rather than row count. It is not chronological. A snapshot directory cannot be overwritten. To expand the dataset, create a new directory and update your config; do not regenerate an existing split.

On Addison's existing checkout, `outputs/datasets/2015_2020/` already contains the preserved 6,798-example, 177-event snapshot and its unchanged splits. Do not run the builder over that directory. Those local files are not part of a fresh clone; teammates must regenerate them or obtain the exact frozen snapshot separately.

## Embeddings

```bash
uv run --extra models python -m models.text_encoder \
  --data outputs/datasets/2015_2020 --representation answers \
  --output outputs/embeddings/2015_2020

uv run --extra models python -m models.text_encoder \
  --data outputs/datasets/2015_2020 --representation qa \
  --output outputs/embeddings/2015_2020
```

Uses frozen `all-MiniLM-L6-v2` at a fixed revision. Answer-only and joint Q&A share one implementation. Long segments are chunked without discarding tokens; long questions are split into 96-token parts and repeated against answer chunks. Cache files retain both segment vectors and interview means. Input hashes prevent using a cache with a different snapshot. Encoder downloads live under `outputs/huggingface/`.

Existing answer/Q&A caches were migrated on Addison's checkout; these commands reuse them. A fresh clone downloads the encoder and computes embeddings.

## Train and evaluate

```bash
uv run --extra models python -m models.train --config models/configs/archive/2015_2020/regression.json
uv run --extra models python -m models.train --config models/configs/archive/2015_2020/classification.json
uv run --extra models python -m models.train --config models/configs/archive/2015_2020/control.json
uv run --extra models python -m models.train --config models/configs/archive/2015_2020/attention.json
uv run --extra models python -m models.train --config models/configs/archive/2015_2020/attention_qa.json
uv run --extra models python -m models.train --config models/configs/archive/2015_2020/attention_binary.json
uv run --extra models python -m models.train --config models/configs/archive/2015_2020/attention_binary_qa.json
```

Use `--data`, `--embeddings`, or `--output` to override config paths. Existing run directories cannot be overwritten. Store a new run under a new name instead.

- Regression predicts `next score - next field mean`; lower is better. Select Ridge alpha on validation MAE, report MAE/RMSE.
- Classification uses post-round examples only: label 1 if the next field-relative score is lower than the completed round, otherwise 0. Ties within 1e-9 count as not improved. Logistic C and thresholds are selected on validation macro-F1, with ROC-AUC tie-breaks. Report class balance, accuracy, balanced accuracy, macro-F1, ROC-AUC, precision/recall and confusion matrices.
- The control predicts the completed round from text and is explicitly retrospective. `control.json` uses field-relative score; set `outcome` to `current_strokes` to run the raw-score control.
- Neural models use a 64-dimensional projection, two 2-head attention layers and masked pooling, with a matched mean-pooling control where configured. Numeric features are identical between controls. Train using AdamW, validation early stopping, and all three fixed seeds. BERT is frozen. Classification selects thresholds on validation data; regression uses MSE with training-only target scaling.
- Preprocessing, vocabulary, IDF, imputation, and scaling are fitted on training rows only. Numeric feature names are explicitly selected, never inferred from all dataframe columns.

Each run saves config/input hashes, fitted models, predictions, metrics, and a report. Neural runs also save weights and training history. Load only trusted local pickle/checkpoint files.

Re-evaluate saved predictions without training:

```bash
uv run --extra models python -m models.evaluate outputs/runs/classification
```

Compare added text information to the statistics-only baseline, not only to majority accuracy. Do not compare regression MAE directly with classification accuracy.

## Independent blending

After the classification run, independently regularized text/statistics predictions can be blended without retraining:

```bash
uv run --extra models python -m models.blend \
  --statistics-run outputs/runs/classification \
  --text-run outputs/runs/classification \
  --text-model tfidf_qa --output outputs/runs/classification_blend
```

The text model must be chosen on validation results, not test performance. Here Q&A TF-IDF is the historical validation-selected variant. Fusion weight and threshold are selected on validation only. Predictions must have identical IDs, labels and splits. The same command supports regression runs and a regression text model such as `bert_answers`.

## Audit

```bash
uv run --extra models python -m models.audit \
  --data outputs/datasets/2015_2020 --output outputs/audits/2015_2020
```

This generates a blind parser/timing worksheet, transcript excerpts and heuristic score flags. It does not change labels. Score mentions may refer to other players or earlier rounds. Current assignments still assume one round per scheduled calendar day: weather delays, local-date offsets and multiple rounds on one date can invalidate this. Confirmed examples are documented in `reports/data_audit.md`. Passing join tests does not prove real-world timing accuracy.

## Code map and tests

| Module | Responsibility |
|---|---|
| `dataset.py` | Targets, inclusion policy, saved splits and snapshot loading |
| `features.py` | Training-fitted statistical/TF-IDF features and cache validation |
| `text_encoder.py` | Frozen answer/Q&A encoding, chunking and caching |
| `linear.py` | Ridge/logistic fitting and validation selection |
| `attention.py` | Small attention/mean-pooling model architecture |
| `training.py` | Shared neural regression/classification loop |
| `train.py` | Config CLI and linear experiment orchestration |
| `evaluate.py` | Common metrics, reporting and saved-prediction evaluation |
| `blend.py` | Independent predictor fusion |
| `audit.py` | Read-only data quality review |

```bash
uv run --extra models --extra dev pytest -q
```

Core collection tests remain unchanged. Modeling tests live in `tests/modeling/` and skip when optional model dependencies are absent. The existing Conda environment can run all tests with `PYTHONPATH=src:. python -m pytest -q`.

## Outputs and previous experiments

Only code, configs, tests and concise reports belong in Git. `outputs/` is ignored and contains datasets, caches, model weights, predictions, logs and the preserved `outputs/legacy_models/` archive. Archived scripts describe the original experimental layout and are reference material, not supported entry points. New code never imports or depends on that archive. Use this README for commands.

See [reports/experiment_summary.md](../reports/experiment_summary.md) for the
earlier experiments and [reports/player_history.md](../reports/player_history.md)
for the later development-only history and language comparisons. The earlier
test split has been inspected repeatedly, and known timing errors remain; neither
report is an independent final evaluation. History features are implemented for
the selected scoring corpus, but this is not a complete career-history source.
Reserve a fresh final evaluation once the methodology is fixed.

## Historical player statistics

`models/history_sources.py` builds full-field prior scoring records independently of interview collection. `models/history.py` attaches recent/longer-term scoring averages, variability, and available-history counts to a new immutable snapshot. `reports/player_history.md` records the initial development comparison; it does not replace the historical reports above.

### Expansion through 2025

The expanded workflow uses 2013–2025 scoring history and a 2015–2025 prediction
cohort. The original 2015–2020 snapshots and configurations remain available.
The new source policy is `data/decisions/history_events_2013_2025.csv`; all earlier
policy decisions, including the 2018 HSBC date correction, are preserved.

```bash
uv run --extra models python -m models.history_sources \
  --start-year 2013 --end-year 2025 --output outputs/history/inventory_2013_2025

uv run --extra models python -m models.history_policy \
  --inventory outputs/history/inventory_2013_2025/candidate_events.csv \
  --scored-events outputs/history/inventory_2013_2025/exclusions.csv \
  --existing-policy data/decisions/history_events.csv \
  --output outputs/history/proposed_events_2013_2025.csv

# Use the saved expanded policy after reviewing new decisions.
uv run --extra models python -m models.history_sources \
  --start-year 2013 --end-year 2025 --offline \
  --events data/decisions/history_events_2013_2025.csv \
  --output outputs/history/2013_2025_v1

uv run --extra models python -m models.dataset \
  --start-year 2015 --end-year 2025 --seed 42 \
  --preserve-splits outputs/datasets/2015_2020_history_v2/event_splits.csv \
  --output outputs/datasets/2015_2025_history_base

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

for config in models/configs/archive/2015_2025/*.json; do
  uv run --extra models python -m models.train --config "$config"
done

for task in regression classification; do
  for feature in current extended; do
    for mode in all screened; do
      run="outputs/runs/2025/history_language_${task}_${feature}_${mode}_v1"
      uv run --extra models python -m models.blend \
        --statistics-run "$run" --text-run "$run" --text-model tfidf_qa \
        --output "outputs/runs/2025/blend_${task}_${feature}_${mode}_v1"
    done
  done
done
```

Use fresh paths for reruns. The commands above show the first expansion from
the old split. To reproduce the expanded assignments without that local artifact,
pass `--preserve-splits data/decisions/prediction_event_splits_2015_2025.csv`
instead. The versioned map contains all 300 expanded event assignments. Omitting
`--preserve-splits` creates a different random experiment.
The option preserves every old event assignment and assigns only added events
approximately 80/10/10. It rejects old events missing from the expanded cohort.
All 2025 configurations use validation-only evaluation. The broad linear runs
subsume the earlier individual statistics/history/text comparisons, so the
narrower configurations do not need separate runs. Controls include both completed-round targets and a seeded
training-text permutation; validation text and all outcome labels remain in
their original order. See [the expanded report](../reports/history_2025.md) for
measured results and provenance.

The six added columns are `history_mean_8`, `history_mean_50`, `history_std_50` (sample standard deviation), `history_n_rounds`, `history_missing`, and `history_std_missing`. Averages use up to the last 8/50 eligible rounds, with no minimum-history exclusion. Missing continuous values are imputed from training rows; entirely missing training columns use a zero computational fallback plus explicit missing flags. Counts refer to this data source, not full career history.

History uses other tournaments completed strictly before `min(interview_date, current_event_start_date)`. Current-event performance remains in the original feature block. Since the development splits are random, all source events assigned validation/test are excluded from the historical reference pool, including when constructing later training features. Eligible source events outside the interview snapshot still contribute. This conservative policy prevents held-out outcomes from entering later training covariates; a future chronological evaluation can define a different information policy explicitly.

### Source eligibility and evidence

`data/decisions/history_events.csv` is a separate, versioned source-scoring policy. It does not modify the collector's decisions or human validation records. `include` requires individual Medal scoring, a single documented 18-hole course, final event status, and agreeing provider/schedule dates. Known format and multi-course exceptions are excluded; unknown or conflicting records stay pending. The initial source range is 2013–2020, including a two-year warm-up.

The `espn_final_metadata_v1` method records the public event URL and the cached response hash. For these rows, `date_status=verified` means checked against the provider's final-event records and the cached schedule. It does **not** mean independently established player completion timestamps or an exhaustive weather/interview audit. Source errors remain possible. The separate disrupted-interview review is still needed before final research conclusions.

The saved policy includes one official local-date override: the 2018 HSBC Champions began October 25, despite the provider's October 24 date. Its evidence and original date are recorded in the policy row. Retain this override when reviewing a regenerated policy; it does not correct inherited interview-round assignments.

To discover/inspect the source inventory in a fresh output location:

```bash
uv run --extra models python -m models.history_sources \
  --start-year 2013 --end-year 2020 --output outputs/history/inventory_2013_2020

# Optional: generate a NEW policy proposal from public final-event metadata.
# Review it before replacing any saved policy decisions.
uv run --extra models python -m models.history_policy \
  --inventory outputs/history/inventory_2013_2020/candidate_events.csv \
  --scored-events outputs/history/inventory_2013_2020/exclusions.csv \
  --output outputs/history/proposed_events.csv

uv run --extra models python -m models.history_sources \
  --start-year 2013 --end-year 2020 --events data/decisions/history_events.csv \
  --offline --output outputs/history/2013_2020_v2
```

The first command fetches missing annual files using the existing immutable HTTP cache. It makes no event approvals. The policy command also supports `--offline` once its event metadata is cached. An empty or incomplete approved policy is allowed and yields explicit exclusions and missing histories, not guessed scores.

### Enrich and compare

Use an existing verified source snapshot, or build a new named development cohort once with `models.dataset`. The initial run used a new `outputs/datasets/2015_2020_history_base` snapshot because the exact historical artifact was absent. Enrichment copies its original example columns, interviews, scores, audit files, and saved split mapping unchanged; it never reassigns splits. The new manifest records parent hashes, history inputs, feature policy, and provenance. Loaders reject changes to files listed in an enriched snapshot manifest.

Enrichment requires the parent prediction dataset, interviews, scores, saved splits, and manifest. It freezes hashes before reading, checks input and copied-file integrity before publication, and writes `history_example_audit.parquet` for every example, including zero-history players. That audit records the cutoff, round count, and nullable latest source completion date; `history_provenance.parquet` identifies each contributing player-round.

```bash
uv run --extra models python -m models.history \
  --snapshot outputs/datasets/2015_2020_history_base \
  --history outputs/history/2013_2020_v2 \
  --output outputs/datasets/2015_2020_history_v2

# The enriched prediction file has new bytes, so its cache is new too.
uv run --extra models python -m models.text_encoder \
  --data outputs/datasets/2015_2020_history_v2 --representation answers \
  --output outputs/embeddings/2015_2020_history_v2

uv run --extra models python -m models.text_encoder \
  --data outputs/datasets/2015_2020_history_v2 --representation qa \
  --output outputs/embeddings/2015_2020_history_v2

for task in regression classification; do
  for variant in current extended current_text extended_text; do
    uv run --extra models python -m models.train \
      --config "models/configs/archive/2015_2020/history_${task}_${variant}.json"
  done
done
```

Use fresh output names when rerunning; none of these commands overwrites a snapshot, corpus, policy, embedding cache, or model run. On this working branch the initial artifacts already exist locally under the paths above and are ignored by Git.

The eight configs hold the cohort, splits, hyperparameter grids, and frozen answer encoder constant. `statistics_feature_set` selects `current` (the unchanged default), `history`, or `current_history`. Both text variants use the same scaled frozen answer embeddings. Classification keeps the existing post-round subset and improvement definition.

All history configs set `development_only=true`: task selection removes test rows before model fitting, prediction, label export, and metric reporting. Reports show validation metrics and preserve the full snapshot only for identity/hash validation. Old configs retain their previous evaluation behavior. Linear and attention models support current/history feature sets in development-only mode; the encoder remains frozen in attention runs. These validation comparisons are exploratory and do not establish an untouched final evaluation.

### Matched language-method comparisons

The expanded experiment reuses this same cohort and saved split to compare history
with four existing text representations: answer-only and Q&A TF-IDF, plus frozen
MiniLM answer-only and Q&A embeddings. For each frozen-embedding representation,
both raw and training-scaled variants are retained. The linear configs fit each
representation with current statistics and again with current statistics plus
history. They also retain language-only and statistics-only baselines. All
vectorizers and scalers are fitted on training rows only.

Attention configs compare uniform mean pooling with learned attention over the
same frozen answer or Q&A segment vectors, each with current statistics and with
current statistics plus history. They use the existing architecture, validation
early stopping, and seeds 42, 43, and 44. Attention changes the segment aggregator
and prediction head; it does not fine-tune MiniLM.

The configs cover both tasks and default to `development_only=true`; neither
linear nor attention runs produce test predictions, labels, or metrics:

```bash
for task in regression classification; do
  for feature_set in current extended; do
    uv run --extra models python -m models.train \
      --config "models/configs/archive/2015_2020/history_language_${task}_${feature_set}.json"
  done
  for representation in answers qa; do
    for feature_set in current extended; do
      uv run --extra models python -m models.train \
        --config "models/configs/archive/2015_2020/history_attention_${task}_${representation}_${feature_set}.json"
    done
  done
done
```

See [the expanded results](../reports/player_history.md#expanded-language-method-comparison)
for validation metrics and limitations. Fine-tuning, forward-looking text
selection, and architecture/window searches remain out of scope.

## Tournament scheduling screen

`tournament_filter` selects `all` (the backward-compatible default) or `screened`. All means every already-eligible event in the selected snapshot; it does not restore excluded scoring formats, add missing interviews, or expand the year range. Screened removes every event marked `exclude=yes` in the CSV configured by `tournament_exclusions`. The same mask applies before training, validation selection, prediction, and label export, including the post-round classification restriction and frozen embedding positions.

The supplied [policy CSV](../data/decisions/pga_tournament_exclusions.csv) contains 325 events from 2015–2025, with 95 flagged. Its [methodology](../data/decisions/pga_tournament_exclusions_methodology.md) describes an AI-assisted heuristic screen for schedule/date-mapping exceptions; ordinary same-day weather delays were not exclusion conditions. A `no` means no confirmed exception was identified, not independently verified interview timing. Do not reinterpret this CSV as manual validation or as evidence that every excluded interview was mislabeled.

The existing snapshot, split mapping, historical features, reference-pool exclusions, and embedding cache remain immutable. Removing an interview event does not invalidate its completed historical scoring records; the history block stays fixed for this experiment. No previously held-out scores are introduced into training history. Screening fails on malformed flags, duplicate IDs, wrong event identities, or incomplete snapshot coverage rather than silently guessing a match. Policy-only events outside the selected snapshot never create examples.

Both mode and CSV path can be overridden from the command line. For example, run the same historical-statistics model under each condition:

```bash
uv run --extra models python -m models.train \
  --config models/configs/archive/2015_2020/screening_regression_extended.json \
  --tournament-filter all \
  --output outputs/runs/screening_regression_extended_all_v1

uv run --extra models python -m models.train \
  --config models/configs/archive/2015_2020/screening_regression_extended.json \
  --tournament-filter screened \
  --tournament-exclusions data/decisions/pga_tournament_exclusions.csv \
  --output outputs/runs/screening_regression_extended_screened_v1
```

The eight `screening_{regression|classification}_{current|extended|current_text|extended_text}.json` configs reuse the previous frozen inputs and grids and default to `screened`, `development_only=true`. Use each under both modes for the full 16-run comparison. Choose fresh output names for reruns; existing runs are never overwritten. The common data-preparation path also applies screening to attention and language-method runs; the expanded NLP screening results are in [player_history.md](../reports/player_history.md#expanded-language-methods-with-tournament-screening).

Each CLI run writes `tournament_screening.csv` with per-event identities, original split, pre/post counts, supplied flag, and actual selection; when a policy is supplied it also copies the original CSV bytes to `tournament_exclusions.csv`. Config/metadata record the mode, policy hash, artifact hashes, and retention counts before task/development restrictions. Hash changes during fitting prevent publication of predictions and metrics. [The screening report](../reports/tournament_screening.md) separates inventory coverage, modeling retention, and model results; absolute metrics across different cohorts do not establish a benefit from screening.
