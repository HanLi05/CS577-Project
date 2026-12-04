# Active experiment recipes

All active JSON configs default to **2015–2025**, the expanded enriched snapshot,
and validation-only evaluation. Run from the repository root:

```bash
uv run --extra models python -m models.train --config models/configs/regression.json
uv run --extra models python -m models.train --config models/configs/regression.json --years 2015 2018 2022 2025
uv run --extra models python -m models.train --config models/configs/regression.json --start-year 2017 --end-year 2023
```

Use either an explicit list or a range. An omitted endpoint means 2015 or 2025.
CLI selection replaces the configured years. The same selection applies to
training and validation examples, while preserving earlier scoring history.

| Config | Task |
|---|---|
| [regression.json](regression.json) | Broad linear next-round regression |
| [classification.json](classification.json) | Broad linear improvement classification |
| [attention_regression.json](attention_regression.json) | Mean pooling versus attention, regression |
| [attention_classification.json](attention_classification.json) | Mean pooling versus attention, classification |
| [control_relative.json](control_relative.json) | Completed-round field-relative diagnostic |
| [control_strokes.json](control_strokes.json) | Completed-round raw-stroke diagnostic |
| [control_shuffled.json](control_shuffled.json) | Shuffled-training-text negative control |

Predictive recipes default to `current_history`; use `--statistics-feature-set
current`, `history`, or `current_history`. Use `--tournament-filter all|screened`
on any recipe, and `--representation answers|qa` on attention recipes.

`output_template` derives the output path from the selected years and comparison
options. `--output PATH` overrides it. Existing results cannot be overwritten.
JSON configs can specify `years: [2015, 2018, 2022]` or `start_year` / `end_year`.
A legacy config with neither selects all years in its explicit snapshot.

See [the modeling guide](../README.md) for preparation, interpretation, and outputs.
[Archived configs](archive/README.md) preserve the original published recipes.
