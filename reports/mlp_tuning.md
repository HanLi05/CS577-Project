# Tuned neural models: statistics, language and combined (proposal experiments 1 and 4)

Completed 2026-12-05 on the [rebuilt 2015–2025 artifacts](rebuild_2026_12_05.md)
(all events, frozen cached MiniLM answer segments). This study adds two things
the proposal requires:
- hyperparameter tuning on validation ("learning rates, regularization, dropout,
  and hidden-layer dimensions")
- neural models with **optional** statistical features, completing experiment 1's
  statistics-only / language-only / combined comparison for the MLP and attention
  models

All results are validation-only. No test predictions, labels or metrics were produced.

## Tuning

`models.tune` ran [`grids/mlp_grid.json`](../models/configs/grids/mlp_grid.json),
24 settings, through ordinary development runs of the mean-pooling MLP with
current+history statistics. It used seed 42 and selected on validation MAE
(regression) or macro-F1 (classification, ties broken by ROC-AUC). The other
settings were unchanged: width 64, batch 64, maximum 30 epochs, patience 5.

| Setting | Grid | Selected: regression | Selected: classification |
|---|---|---:|---:|
| Learning rate | 1e-4, 3e-4, 1e-3 | 3e-4 | 1e-3 |
| Weight decay | 1e-3, 1e-2 | 1e-2 | 1e-2 |
| Dropout | 0.1, 0.3 | 0.3 | 0.1 |
| Head hidden size | 32, 128 | 128 | 128 |
| Seed-42 validation | | MAE 2.0813 | macro-F1 0.7616 |

Hidden size 128 was the most consistent gain: the best 5 regression and best 6
classification settings all use it. The earlier fixed settings (learning rate 3e-4,
weight decay 1e-3, dropout 0.1, hidden 32; trial 2) scored MAE 2.0920 and macro-F1
0.7488 on the same seed. Full trial tables are in
`outputs/tuning/mlp_{regression,classification}/trials.csv`.

The selected settings became [`mlp_regression.json`](../models/configs/mlp_regression.json)
and [`mlp_classification.json`](../models/configs/mlp_classification.json). Attention
uses **the same** training and head settings, so the pooling comparison stays
matched. Each recipe was then run at seeds 42, 43 and 44, with statistics and
language-only (`--statistics-feature-set none`).

## Results

Validation; neural cells are seed mean ± population SD. Linear rows come from
the [rebuilt linear runs](rebuild_2026_12_05.md) on the same validation set.

### Regression (MAE / RMSE, lower is better)

| Inputs | Linear (Ridge) | Tuned MLP (mean pooling) | Tuned attention |
|---|---:|---:|---:|
| Constant | 2.1551 / 2.7289 | — | — |
| Statistics only | **2.0837 / 2.6409** | — | — |
| Language only (MiniLM answers) | 2.1508 / 2.7152 | 2.1472 ± 0.0035 / 2.7179 ± 0.0031 | 2.1444 ± 0.0093 / 2.7074 ± 0.0111 |
| Statistics + language | 2.0857 / 2.6439 | 2.0866 ± 0.0037 / 2.6470 ± 0.0012 | 2.0952 ± 0.0054 / 2.6574 ± 0.0035 |

### Classification (macro-F1 / ROC-AUC, higher is better; post-round only)

| Inputs | Linear (logistic) | Tuned MLP (mean pooling) | Tuned attention |
|---|---:|---:|---:|
| Majority | 0.4455 / 0.5000 | — | — |
| Statistics only | **0.7715 / 0.8748** | — | — |
| Language only (MiniLM answers) | 0.5834 / 0.6103 | 0.5965 ± 0.0035 / 0.6395 ± 0.0050 | 0.5965 ± 0.0023 / 0.6521 ± 0.0022 |
| Statistics + language | 0.7715 / 0.8764 | 0.7612 ± 0.0042 / 0.8660 ± 0.0032 | 0.7655 ± 0.0063 / 0.8710 ± 0.0009 |

### Effect of tuning (statistics + language, answers, all events)

| Model | Fixed settings ([history_2025](history_2025.md#frozen-segment-mean-pooling-versus-attention)) | Tuned |
|---|---:|---:|
| MLP regression MAE | 2.0945 ± 0.0027 | 2.0866 ± 0.0037 |
| Attention regression MAE | 2.1013 ± 0.0026 | 2.0952 ± 0.0054 |
| MLP classification macro-F1 | 0.7450 ± 0.0017 | 0.7612 ± 0.0042 |
| Attention classification macro-F1 | 0.7255 ± 0.0079 | 0.7655 ± 0.0063 |

## Interpretation

- **Experiment 1:** language alone is weak but real. All language-only models beat
  the constant/majority baselines; neural language-only beats linear MiniLM
  slightly (MAE 2.144–2.147 vs. 2.151; macro-F1 0.597 vs. 0.583). Adding language
  to statistics does not beat statistics alone in either task, for any family.
  The best combined models are within about 0.003 MAE and 0.006 macro-F1 of the
  linear statistics baseline.
- **Nonlinearity does not help:** tuned MLPs do not beat linear models on the
  same inputs.
- **Experiment 4:** with matched tuned settings, mean pooling is better for
  regression (2.0866 vs. 2.0952) and attention marginally better for
  classification (0.7655 vs. 0.7612, overlapping within about 1 SD). Neither
  is consistently better. The learned attention is nearly uniform (see
  [interpretability](interpretability.md)).
- **Tuning closed most of the gap** between neural and linear models, especially
  for attention classification (+0.040 macro-F1), but did not reverse it.

## Limits

Settings were selected on seed 42 of the same validation set that is reported,
so tuned validation scores are optimistic. Step 8's untouched test evaluation
addresses this. Attention shares the MLP's selected settings rather than its own
search. The language-only neural model uses the MLP-selected settings. The grid
is small, and only answers, all events and current+history statistics were tuned.

## Reproduction

```bash
for t in regression classification; do
  uv run --extra models python -m models.tune --config models/configs/attention_$t.json \
    --grid models/configs/grids/mlp_grid.json --output outputs/tuning/mlp_$t
  for s in current_history none; do
    uv run --extra models python -m models.train --config models/configs/mlp_$t.json --statistics-feature-set $s
  done
done
```
