# Experiment index

This page maps the project's prediction experiments to their configs, run
commands, reports, and local outputs. For the shared implementation and complete
data-preparation workflow, start with the [modeling README](../models/README.md).

## What is being tested

| Study | Comparison and status | Results and limitations |
|---|---|---|
| Earlier prediction baselines | Statistics, TF-IDF, frozen MiniLM/BERT-family embeddings, attention, and blending on the earlier 6,798-example snapshot. These are historical test-set results; that test split has been inspected repeatedly. | [experiment_summary.md](experiment_summary.md), plus the detailed [regression](regression.md), [classification](binary.md), [attention](attention.md), and [fusion](fusion_qa.md) reports. Do not treat these as a final independent evaluation. |
| Player history and language methods | On a new 6,795-example, 177-event cohort, compare current statistics with current-plus-history. Add answer/Q&A TF-IDF, frozen MiniLM answer/Q&A vectors (raw and scaled), and mean pooling versus learned attention. Regression and classification use matched inputs. These runs are development-only: they report validation results and do not produce test predictions or metrics. | [player_history.md](player_history.md). The measured gains are exploratory, selected on the same 18-event validation set, and do not establish generalization. |
| Tournament screening | Compare `all` versus a heuristic `screened` event set using the frozen history-v2 snapshot and development-only evaluation. The original matched screen runs use statistics/history and frozen answer embeddings; the expanded language study applies screening to TF-IDF, MiniLM answer/Q&A, and attention variants. Screening is not a manual timing audit. | [tournament_screening.md](tournament_screening.md) and the [screened language/attention comparison](player_history.md#expanded-language-methods-with-tournament-screening). Read both reports' policy and selection caveats before interpreting differences. |

The current history features cover a selected, policy-filtered scoring corpus;
they are not complete career histories. The data-quality and timing limitations
described in the reports remain relevant across studies.

## How to run

Run commands from the repository root. Install the optional model and test
dependencies with Python 3.12:

```bash
uv sync --python 3.12 --extra models --extra dev --locked
```

The prediction snapshots, history corpus, embeddings, fitted models, and run
reports are generated under the ignored `outputs/` directory; they are not
committed. A fresh checkout must first create or obtain the required source
datasets and then build the snapshots and caches. Follow the
[data, split, and embedding instructions](../models/README.md#data-and-frozen-splits),
then the [history preparation instructions](../models/README.md#historical-player-statistics).
The exact historical input artifacts used for the published results are not
bundled with the repository.

### Player-history and language comparisons

The eight initial history configs are named
`history_{regression|classification}_{current|extended|current_text|extended_text}.json`.
After preparing the history-v2 snapshot and answer embeddings, run them with:

```bash
for task in regression classification; do
  for variant in current extended current_text extended_text; do
    uv run --extra models python -m models.train \
      --config "models/configs/history_${task}_${variant}.json"
  done
done
```

The expanded linear comparisons use
`history_language_{task}_{current|extended}.json`; attention comparisons use
`history_attention_{task}_{answers|qa}_{current|extended}.json`. For example:

```bash
uv run --extra models python -m models.train \
  --config models/configs/history_language_regression_current.json

uv run --extra models python -m models.train \
  --config models/configs/history_attention_regression_answers_current.json
```

All of these configs default to `development_only=true`. The full matched
language/attention command loops and method details are in the
[modeling README](../models/README.md#matched-language-method-comparisons).

### Tournament-screening comparisons

The `screening_{task}_{variant}.json` configs default to the screened policy.
The [screening report](tournament_screening.md#selected-settings-and-reproduction)
contains the full 16-run matrix; to run one config in `all` mode, pass an explicit
mode and a fresh output directory:

```bash
uv run --extra models python -m models.train \
  --config models/configs/screening_regression_current.json \
  --tournament-filter all \
  --output outputs/runs/screening_regression_current_all_v1
```

Existing run directories are not overwritten. Use a new `--output` path for
reruns and preserve each run's config, input hashes, metrics, and predictions
together.

## Where files and results live

| Location | Contents |
|---|---|
| [`src/golf_matching/`](../src/golf_matching/) | Interview collection, parsing, matching, and dataset preparation |
| [`models/`](../models/) | Prediction datasets, history enrichment, text encoders, models, evaluation, and CLI entry points |
| [`models/configs/`](../models/configs/) | Versioned JSON configs for baseline, history/language, attention, and screening runs |
| [`data/decisions/`](../data/decisions/) | Versioned collection and history/screening policy inputs |
| [`reports/`](./) | Versioned experiment summaries, results, methodology, and limitations |
| `outputs/datasets/` | Local prediction snapshots and split mappings |
| `outputs/history/` | Local full-field scoring corpus and provenance |
| `outputs/embeddings/` | Local frozen MiniLM vector caches |
| `outputs/runs/` | Per-run configs, metadata, fitted models, predictions, metrics, and reports |

The run directory is taken from each config's `output` field unless overridden
on the command line. The result tables in the versioned reports are the
shareable summaries; local run folders and large generated artifacts remain
ignored by Git. For supported commands and config semantics, use the
[modeling README](../models/README.md).
