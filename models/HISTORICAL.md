# Historical reproduction

Use this guide to repeat a published experiment with its original inputs and
settings. For new experiments, use the [active modeling workflow](README.md).
Commands run from the repository root after the standard environment setup.

## Required artifacts

| Study | Config directory | Prediction snapshot and embedding directory |
|---|---|---|
| Original 2015–2020 baselines | `configs/archive/2015_2020/`: regression, classification, control, attention | `outputs/datasets/2015_2020`, `outputs/embeddings/2015_2020` |
| 2015–2020 history/language/screening | Same directory: `history_*`, `screening_*` | `outputs/datasets/2015_2020_history_v2`, `outputs/embeddings/2015_2020_history_v2` |
| Expanded 2015–2025 study | `configs/archive/2015_2025/` | `outputs/datasets/2015_2025_history_v1`, `outputs/embeddings/2015_2025_history_v1` |

Frozen snapshots, matching caches, and saved runs are not included in Git.
Obtain the exact artifacts to reproduce a historical metric. Rebuilding from
current collection inputs can change the cohort: the original baseline had
6,798 examples, while the later history study had 6,795. An active run with
`--end-year 2020` is a new comparison, not a guarantee of identical old results.

The expanded preparation procedure is in [Prepare data](README.md#prepare-data).
Earlier corpus and enrichment details are in the
[player-history report](../reports/player_history.md#artifacts-and-reproducibility).
Keep the recorded event splits and source-policy decisions; use fresh output
paths when rebuilding any artifact.

## Run one archived recipe

Archived JSON files retain their exact original contents. Their `data`,
`embeddings`, and `output` fields identify the original artifacts. Override
`--output` to avoid an existing run:

```bash
uv run --extra models python -m models.train \
  --config models/configs/archive/2015_2020/history_language_regression_extended.json \
  --output outputs/runs/reproduce_2015_2020_history_regression
```

The original baseline recipes may report test metrics. History and expanded
recipes set `development_only=true`. For the earlier all/screened comparison,
follow the [screening command matrix](../reports/tournament_screening.md#selected-settings-and-reproduction).

## Expanded 2015–2025 matrix

The 30 archived configs cover eight broad linear, sixteen three-seed neural,
and six diagnostic runs. With the matching snapshot and caches already prepared:

```bash
for config in models/configs/archive/2015_2025/*.json; do
  name=$(basename "$config" .json)
  uv run --extra models python -m models.train --config "$config" \
    --output "outputs/runs/reproduce_2015_2025/$name"
done

for task in regression classification; do
  for feature in current extended; do
    for mode in all screened; do
      run="outputs/runs/reproduce_2015_2025/history_language_${task}_${feature}_${mode}"
      uv run --extra models python -m models.blend \
        --statistics-run "$run" --text-run "$run" --text-model tfidf_qa \
        --output "outputs/runs/reproduce_2015_2025/blend_${task}_${feature}_${mode}"
    done
  done
done
```

These loops train the full matrix; they are not needed for setup or a single
experiment. Use another output prefix for subsequent reruns. Published expanded
runs remain under `outputs/runs/2025/`; the [report](../reports/history_2025.md)
records their results and provenance.
