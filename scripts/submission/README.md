# Predicting golfers' next-round performance from interviews (CS 577 final project)

Eugene Zhang, Han Li, Addison Zucek, Purdue University.

Does what a golfer says in a press-conference interview help predict their next
round beyond scoring statistics? This code collects ASAP Sports interview
transcripts (2015–2025) and round scores, aligns each interview with the round it
follows, and compares statistical, language and combined models:
- Ridge/logistic models over TF-IDF and frozen MiniLM features
- tuned MLPs
- segment attention vs. mean pooling
- a fine-tuned encoder
- forward-looking subsets
- a player-shuffle control

Two tasks:
- **Regression:** predict next-round strokes relative to the field mean (MAE/RMSE).
- **Classification:** predict whether the golfer improves on the completed round (macro-F1/ROC-AUC).

## 1. Setup

Requirements: Linux, [uv](https://docs.astral.sh/uv/), internet access for the
first run. An NVIDIA GPU is recommended; everything also runs on CPU, more
slowly. Tested with Python 3.12, torch 2.8.0 (CUDA 12.8 wheels) on an RTX 3070.

```bash
./setup.sh            # uv sync --python 3.12 --locked --extra models --extra dev
uv run pytest -q      # optional: 329 unit/integration tests (about 4 minutes)
```

## 2. Reproduce the results (included snapshot)

The zip includes the frozen prediction snapshot
`outputs/datasets/2015_2025_history_v1/`: 11,874 interviews, 300 events,
event-grouped 80/10/10 splits, statistics and past-only player history.
Training starts from it directly, so you don't have to re-scrape the sources.

```bash
./reproduce.sh        # encode text (MiniLM), run the final test once, score frozen vs. fine-tuned MiniLM on test
./reproduce.sh --all  # also rerun every validation experiment (experiments 1-7)
```

- **Step 1** caches frozen MiniLM vectors for every question/answer segment.
  It downloads `sentence-transformers/all-MiniLM-L6-v2` on first use and takes
  minutes on a GPU.
- **Step 3** trains the six frozen final configs in `models/configs/final/`. Their
  hashes are pinned in `FREEZE.json`. Outputs go to `outputs/final_test/`, and the
  tables to `outputs/final_test/summary.md`.
- **Step 4** trains the experiment 5 frozen and fine-tuned MiniLM checkpoints if they
  are missing (about 35 minutes on an RTX 3070), then scores them on the test split
  with `models.finetune_test`. Tables go to `outputs/final_test/finetune/summary.md`.
- **Results can differ in the last decimal places from the report** on other
  hardware and in re-encoded vectors, mainly for the neural models.

Every run writes `config.json`, `predictions.csv`, `metadata.json` (metrics,
selected hyperparameters) and `REPORT.md` under its output directory. Existing
outputs are never overwritten. Pass `--output PATH` to repeat a run.

### Which command produces which result

| Report result | Command (`uv run --extra models python -m ...`) |
|---|---|
| Linear statistics / language / combined (exps. 1–2) | `models.train --config models/configs/{regression,classification}.json` |
| Tuned MLP and attention vs. mean pooling (exps. 3–4) | `models.train --config models/configs/mlp_{regression,classification}.json` |
| Language-only neural (exp. 1) | the same, plus `--statistics-feature-set none` |
| Hyperparameter grid (exp. 3) | `models.tune --config models/configs/attention_regression.json --grid models/configs/grids/mlp_grid.json --output outputs/tuning/mlp_regression` |
| Frozen vs. fine-tuned MiniLM (exp. 5) | `models.train --config models/configs/finetune_{regression,classification}.json` |
| Forward-looking subsets (exp. 6) | `models.train --config models/configs/forward_{regression,classification}.json` |
| Tagger accuracy on the annotated sample | `models.forward score outputs/audits/forward_v1` (needs the sample; `models.forward sample` draws a new one) |
| Player-shuffle control (exp. 7) | `models.train --config models/configs/regression.json --shuffle-scope event_round --shuffle-seed 1` (repeat seeds) |
| Attention weights, residuals, coefficients | `models.interpret {weights,residuals,coefficients} ...` on a run directory |
| Final held-out test | `models.final_test run` then `models.final_test summarize` |
| Frozen vs. fine-tuned MiniLM on the test set (exp. 5) | `models.finetune_test` (after the exp. 5 runs and the final test) |

All development runs evaluate on validation only (`development_only: true`); test
rows are excluded before fitting. Only `models.final_test` and `models.finetune_test`
touch the test split.

## 3. Full pipeline from raw sources (optional, hours)

This rebuilds the included snapshot from scratch. The initial downloads take
hours; later runs reuse the cache in `data/raw/`.

```bash
uv run golf-match prepare                       # download ASAP Sports transcripts and golfastR scores
uv run python scripts/approve_players.py        # apply committed player-identity decisions
uv run golf-match align                         # match interviews to rounds -> data/processed/
uv run --extra models python -m models.dataset \
  --preserve-splits data/decisions/prediction_event_splits_2015_2025.csv \
  --output outputs/datasets/2015_2025_history_base
uv run --extra models python -m models.history_sources \
  --events data/decisions/history_events_2013_2025.csv --output outputs/history/2013_2025_v1
uv run --extra models python -m models.history --snapshot outputs/datasets/2015_2025_history_base \
  --history outputs/history/2013_2025_v1 --output outputs/datasets/2015_2025_history_v1
```

If `prepare` ends with "run align before build", continue with the next two
commands. Snapshots are content-hashed: a rebuild into the same path is refused,
so remove or rename the included snapshot first. Sources can change over time,
so a rebuild may not be byte-identical.

## 4. Code layout

```text
setup.sh, reproduce.sh   Environment setup and one-command reproduction
src/golf_matching/       Collection, transcript parsing, interview-round matching (golf-match CLI)
scripts/                 Player-approval helper
models/                  Dataset building, history features, text encoding, features, training
  train.py               Entry point for every experiment (linear, attention/MLP, fine-tuning)
  forward.py             Forward-looking lexicon tagging, subsets, blind annotation sample
  finetune.py, tune.py   Fine-tuned encoder; validation hyperparameter grid
  interpret.py           Attention weights, residual analysis, text coefficients
  final_test.py          Frozen one-time test evaluation with event-bootstrap intervals
  finetune_test.py       Test scoring of the experiment 5 frozen and fine-tuned checkpoints
  configs/               Experiment recipes; final/ holds the frozen test configs
data/decisions/          Versioned decisions: events, player approvals, splits, lexicon, screening
outputs/datasets/        Included prediction snapshot (generated outputs also go under outputs/)
tests/                   Unit and integration tests
```
