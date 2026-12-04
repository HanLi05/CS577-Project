# Experiment results

The default modeling workflow covers **2015–2025**. Use the
[modeling guide](../models/README.md) and [active configs](../models/configs/README.md)
to select arbitrary years, an inclusive range, history features, and screening.

## Current study

[History and experiments through 2025](history_2025.md) reports 11,874 prediction
examples across 300 events, with 2013–2025 scoring history. It compares linear
statistics/language models, frozen-segment attention, tournament screening,
independent blending, and retrospective controls. All results are validation-only.

The main findings are that scoring history improves regression, text contributes
little beyond statistics plus history, and learned attention has no consistent
advantage over mean pooling. Different year selections change both training and
validation populations, so absolute metric changes do not isolate a training-data
benefit. The year-selection refactor does not change these published results.

## Report index

| Report | Scope |
|---|---|
| [history_2025.md](history_2025.md) | Expanded 2015–2025 study; current reference results |
| [player_history.md](player_history.md) | Earlier 2015–2020 history, language, and attention comparisons on 6,795 examples |
| [tournament_screening.md](tournament_screening.md) | Earlier matched scheduling-screen comparisons |
| [experiment_summary.md](experiment_summary.md) | Historical baseline experiments on the 6,798-example snapshot |
| [regression.md](regression.md), [binary.md](binary.md) | Historical regression and classification details |
| [attention.md](attention.md), [fusion_qa.md](fusion_qa.md) | Historical neural and blending results |
| [control.md](control.md) | Historical completed-round positive/negative controls |
| [data_audit.md](data_audit.md) | Known timing/label limitations and audit findings |

The earlier test split has been inspected repeatedly. Later development runs
exclude test predictions and labels, but reuse validation for selection. None
of these reports establishes an independent final evaluation. The supplied
scheduling screen is a heuristic, not certified interview-label cleaning.

## Running comparisons

```bash
# Default full study.
uv run --extra models python -m models.train --config models/configs/regression.json

# Any chosen years, using the same model settings.
uv run --extra models python -m models.train --config models/configs/regression.json \
  --years 2015 2018 2022 2025

# Original prediction period, using the shared active workflow.
uv run --extra models python -m models.train --config models/configs/regression.json \
  --end-year 2020
```

The [modeling guide](../models/README.md#outputs-evaluation-and-blending) explains
output names, selection audits, evaluation, and blending. Use matched selected
cohorts to compare features or architectures. An arbitrary year selection is
still evaluated on the preserved random event splits; it is not chronological.

For exact historical recipes, use [the config archive](../models/configs/archive/README.md)
and [historical reproduction commands](../models/HISTORICAL.md). The expanded
report's original 30 configs are in `models/configs/archive/2015_2025/`; its eight
additional blends use the saved linear predictions. Existing local artifacts
remain in their original locations and are not bundled with a fresh checkout.

## File map

| Location | Contents |
|---|---|
| [models/](../models/) | Shared preparation, fitting, and evaluation code |
| [models/configs/](../models/configs/) | Active shared recipes plus historical archive |
| [data/decisions/](../data/decisions/) | Versioned source policies, screen, and expanded event split map |
| `outputs/datasets/` | Immutable prediction snapshots |
| `outputs/history/` | Scoring-history corpus and provenance |
| `outputs/embeddings/` | Frozen MiniLM caches |
| `outputs/runs/` | Saved configs, audits, predictions, metrics, models, and reports |

Only code, configs, tests, and concise reports belong in Git. Generated outputs
are local ignored artifacts; published tables in this directory remain the
shareable result summaries.
