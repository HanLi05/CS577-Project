# Golf interviews and round performance

Does interview language help predict a golfer's next round beyond scoring
statistics? This repository collects interviews and scores, builds prediction
datasets, and compares statistical and language models.

The default study uses **2015–2025 interviews**, **2013–2025 scoring history**,
and 11,874 prediction examples across 300 events. Any prediction years can be
selected, including nonconsecutive years.

## Start here

| Task | Guide |
|---|---|
| Prepare data and run models | [Modeling guide](models/README.md) |
| Find experiments and results | [Experiment index](reports/README.md) |
| Choose a model | [Active configs](models/configs/README.md) |
| Inspect collection, matching, or dataset fields | [Collection reference](docs/collection.md) |
| Reproduce an earlier experiment | [Historical reproduction](models/HISTORICAL.md) |

## Setup and first run

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). Run from the repository root:

```bash
uv sync --python 3.12 --extra models --extra dev --locked
```

**A fresh clone does not contain datasets or embeddings.** First collect the
source data below, then follow [model preparation](models/README.md#prepare-data).
If you already have the frozen snapshot and caches, run:

```bash
# Default: every year from 2015 through 2025.
uv run --extra models python -m models.train --config models/configs/regression.json

# Any selected years. Alternatively: --start-year 2017 --end-year 2023
uv run --extra models python -m models.train --config models/configs/regression.json \
  --years 2015 2018 2022 2025
```

Year selection filters training and validation examples together while preserving
saved event splits and earlier scoring history. Existing outputs are never
overwritten; use `--output PATH` for a repeat run.

For the course submission, `setup.sh` performs the same `uv sync`, `reproduce.sh`
encodes text and runs the frozen final test, and `uv run python scripts/make_submission.py`
builds `dist/cs577_golf_interviews.zip`. That zip contains the code, configs, tests,
decisions and prediction snapshot, with `scripts/submission/README.md` as its README.

## Running the pipeline

The supplied decision tables select the collection events. Initial downloads can
take hours; later runs reuse the cache.

```bash
uv run golf-match prepare
uv run python scripts/approve_players.py
uv run golf-match align
```

If `prepare` reports “run align before build,” continue with player approval and
`align`. This produces `data/processed/dataset.parquet` and `scores.parquet`.
See the [collection reference](docs/collection.md#running-the-pipeline) for offline
runs, manual decisions, and troubleshooting.

## Repository layout

```text
src/golf_matching/    Interview collection, parsing, matching, and CLI
scripts/             Player-approval helper
models/              Prediction preparation, features, training, and evaluation
  configs/           Eleven active recipes; archive/ preserves published recipes
data/decisions/      Versioned event policies, approvals, and saved split map
reports/             Experiment index and measured results
docs/                Collection reference and historical implementation notes
tests/               Collection and modeling tests
proposal.md          Original research proposal
pyproject.toml       Package metadata and dependencies; uv.lock pins versions
```

Generated files are ignored by Git: `data/raw/` (downloads), `data/processed/`
(collection outputs), and `outputs/` (prediction datasets, history, embeddings,
and model runs). Keep new code in the existing collection or modeling package;
put experiment settings in configs and results in reports.

## Tests and interpretation

```bash
uv run --locked --extra models --extra dev pytest -q
```

Splits are random tournament groups, not chronological. Active recipes report
validation results; the historical test split has been explored previously.
Known interview-timing errors remain, and the tournament screen is a heuristic.
Read the [current results and limitations](reports/history_2025.md) before drawing
research conclusions.
