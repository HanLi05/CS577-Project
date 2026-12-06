# Active configs

All thirteen recipes use the expanded snapshot, **2015–2025** by default, and
validation-only evaluation. See [training and year selection](../README.md#train-and-select-years)
for commands and [experiment options](../README.md#experiment-options) for overrides.

| Config | What it fits |
|---|---|
| [regression.json](regression.json) | Next-round Ridge: statistics, TF-IDF, MiniLM, and combined features |
| [classification.json](classification.json) | Logistic improvement classification with the same representations |
| [attention_regression.json](attention_regression.json) | Mean pooling vs. learned attention, regression |
| [attention_classification.json](attention_classification.json) | Mean pooling vs. learned attention, classification |
| [forward_regression.json](forward_regression.json) | Experiment 6: full vs. forward-looking, non-forward, length-matched random and category-ablated segments (Ridge) |
| [forward_classification.json](forward_classification.json) | The same segment comparison for improvement classification (logistic) |
| [mlp_regression.json](mlp_regression.json) | Validation-tuned MLP (mean pooling) and attention with identical settings; add `--statistics-feature-set none` for language-only |
| [mlp_classification.json](mlp_classification.json) | The same tuned comparison for improvement classification |
| [finetune_regression.json](finetune_regression.json) | Experiment 5: frozen vs. top-2-layer fine-tuned MiniLM, mean-pool head, regression |
| [finetune_classification.json](finetune_classification.json) | The same comparison for improvement classification |
| [control_relative.json](control_relative.json) | Completed-round field-relative diagnostic |
| [control_strokes.json](control_strokes.json) | Completed-round raw-stroke diagnostic |
| [control_shuffled.json](control_shuffled.json) | Shuffled-training-text negative control |

Predictive recipes default to `current_history`; attention defaults to `answers`.
All recipes default to unscreened (`all`) events. CLI options override these
choices without requiring duplicate configs. Any recipe accepts
`--shuffle-scope event_round --shuffle-seed N` for the player-specific language control.
Tuned recipes record their grid and selected trial under `tuning`
([grids/mlp_grid.json](grids/mlp_grid.json)). Forward recipes also set `forward_lexicon` and `subset_seed` (for `random_matched`).

## Final test configs (`final/`)

[`final/`](final/) holds the six configs frozen for the single held-out test
evaluation (linear, tuned neural with statistics, tuned neural language-only, for
each task). They have `development_only: false` and fixed outputs under
`outputs/final_test/`. [`final/FREEZE.json`](final/FREEZE.json) records their hashes;
**do not edit them**. Run them only through `python -m models.final_test`
([spec](../../docs/superpowers/specs/2026-12-06-final-test-design.md)).

For a custom JSON config, set `years` to an integer list or use `start_year` /
`end_year`, never both. `output_template` derives paths from years and options;
`--output` overrides it. A legacy config with no year selection uses its whole
snapshot. Keep published recipes in the [archive](archive/README.md).
