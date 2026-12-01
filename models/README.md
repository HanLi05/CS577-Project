# Golf prediction models

A single modeling package for the existing interview collection pipeline. Run commands from the repository root. The collector remains in `src/golf_matching/`; modeling never edits its decision worksheets.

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
uv run --extra models python -m models.train --config models/configs/regression.json
uv run --extra models python -m models.train --config models/configs/classification.json
uv run --extra models python -m models.train --config models/configs/control.json
uv run --extra models python -m models.train --config models/configs/attention.json
uv run --extra models python -m models.train --config models/configs/attention_qa.json
uv run --extra models python -m models.train --config models/configs/attention_binary.json
uv run --extra models python -m models.train --config models/configs/attention_binary_qa.json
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

See `reports/experiment_summary.md` for results. The test split has already been inspected repeatedly; small improvements are exploratory. Known timing errors and missing player-history controls remain. Reserve a fresh final evaluation once the methodology is fixed.
