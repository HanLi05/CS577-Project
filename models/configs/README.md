# Active configs

All seven recipes use the expanded snapshot, **2015–2025** by default, and
validation-only evaluation. See [training and year selection](../README.md#train-and-select-years)
for commands and [experiment options](../README.md#experiment-options) for overrides.

| Config | What it fits |
|---|---|
| [regression.json](regression.json) | Next-round Ridge: statistics, TF-IDF, MiniLM, and combined features |
| [classification.json](classification.json) | Logistic improvement classification with the same representations |
| [attention_regression.json](attention_regression.json) | Mean pooling vs. learned attention, regression |
| [attention_classification.json](attention_classification.json) | Mean pooling vs. learned attention, classification |
| [control_relative.json](control_relative.json) | Completed-round field-relative diagnostic |
| [control_strokes.json](control_strokes.json) | Completed-round raw-stroke diagnostic |
| [control_shuffled.json](control_shuffled.json) | Shuffled-training-text negative control |

Predictive recipes default to `current_history`; attention defaults to `answers`.
All recipes default to unscreened (`all`) events. CLI options override these
choices without requiring duplicate configs.

For a custom JSON config, set `years` to an integer list or use `start_year` /
`end_year`, never both. `output_template` derives paths from years and options;
`--output` overrides it. A legacy config with no year selection uses its whole
snapshot. Keep published recipes in the [archive](archive/README.md).
