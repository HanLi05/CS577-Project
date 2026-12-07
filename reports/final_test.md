# Final held-out test evaluation (run once)

Run 2026-12-06 under the [frozen spec](../docs/superpowers/specs/2026-12-06-final-test-design.md):
six configs in `models/configs/final/`, hash-checked against `FREEZE.json`, each run
exactly once (`outputs/final_test/LOCK.json`). Models are fitted on train, with
settings, thresholds and early stopping selected on validation. Numbers come
from `outputs/final_test/summary.md`. Intervals are 95% event-clustered bootstrap
(2,000 draws). Neural results are the mean ± SD over seeds 42–44.

Populations:
- **All test:** 30 events, 1,059 regression rows, 848 post-round classification rows.
- **Unseen:** the 12 2021–2024 test events, which no earlier run had predicted
  or scored. 519 regression rows, 399 classification rows.

## Regression (MAE, lower is better)

| Model | All test | Unseen 2021–24 |
|---|---:|---:|
| Mean baseline | 2.4081 | 2.4195 |
| Statistics (Ridge) | 2.2958 | 2.2934 |
| TF-IDF Q&A only | 2.3425 | 2.3380 |
| MiniLM answers only | 2.3803 | 2.3816 |
| Neural language-only, mean pool / attention | 2.3879 / 2.3885 | 2.3855 / 2.3936 |
| Statistics + TF-IDF | **2.2912** | **2.2866** |
| Statistics + MiniLM | 2.2907 | 2.2868 |
| MLP + statistics, mean pool / attention | 2.3141 / 2.3120 | 2.3127 / 2.3064 |

## Classification (macro-F1, higher is better)

| Model | All test | Unseen 2021–24 |
|---|---:|---:|
| Majority | 0.4432 | 0.4380 |
| Statistics (logistic) | 0.7310 | 0.6939 |
| TF-IDF Q&A only | 0.6500 | 0.6297 |
| MiniLM answers only | 0.5806 | 0.5318 |
| Neural language-only, mean pool / attention | 0.6145 / 0.6095 | 0.5663 / 0.5703 |
| Statistics + TF-IDF | 0.7346 | 0.7082 |
| Statistics + MiniLM | 0.7358 | **0.7083** |
| MLP + statistics, mean pool / attention | **0.7435** / 0.7393 | 0.7045 / 0.6962 |

## Pre-registered comparisons (all-test population; 95% interval)

| Comparison | ΔMAE | Δmacro-F1 |
|---|---:|---:|
| Statistics − baseline | −0.112 [−0.167, −0.056] | +0.288 [+0.254, +0.324] |
| TF-IDF only − baseline | −0.066 [−0.097, −0.031] | +0.207 [+0.162, +0.249] |
| MiniLM only − baseline | −0.028 [−0.049, −0.003] | +0.137 [+0.098, +0.182] |
| Stats + TF-IDF − statistics | −0.0046 [−0.0102, +0.0013] | +0.0036 [−0.0077, +0.0131] |
| Stats + MiniLM − statistics | **−0.0051 [−0.0097, −0.0002]** | +0.0048 [−0.0078, +0.0150] |
| MLP (mean pool) − statistics (linear) | **+0.0183 [+0.0048, +0.0324]** (worse) | +0.0124 [−0.0031, +0.0255] |
| Attention − mean pool | −0.0022 [−0.0125, +0.0070] | −0.0042 [−0.0152, +0.0052] |
| TF-IDF forward − random-matched | −0.0017 [−0.0175, +0.0161] | +0.0310 [−0.0056, +0.0596] |
| MiniLM forward − random-matched | −0.0085 [−0.0267, +0.0121] | +0.0002 [−0.0318, +0.0401] |
| Stats + TF-IDF forward − statistics | −0.0033 [−0.0095, +0.0029] | −0.0036 [−0.0161, +0.0048] |

On the unseen events, adding language to linear statistics gives
ΔMAE −0.0068 [−0.0174, +0.0043] for TF-IDF and −0.0066 [−0.0138, +0.0002] for MiniLM.
For classification, Δmacro-F1 is +0.0142 [+0.0000, +0.0300] for TF-IDF and
+0.0144 [−0.0002, +0.0274] for MiniLM.

## Frozen versus fine-tuned encoder (experiment 5)

The saved [experiment 5](finetune.md) checkpoints (`frozen` and `finetune_top2`, seeds
42–44) were applied to the same test rows without retraining. Each checkpoint keeps its
training-fitted statistics transform, validation-selected epoch and, for classification,
its validation-selected threshold. The statistics row is the linear run above. Intervals
use the same 95% event-clustered bootstrap (2,000 draws). Recomputed validation
predictions match the saved runs (regression exactly; classification probabilities
within 0.002, identical labels).

| Model | Regression MAE, all test | Unseen 2021–24 | Macro-F1, all test | Unseen 2021–24 |
|---|---:|---:|---:|---:|
| Statistics (linear) | **2.2958** | **2.2934** | **0.7310** | **0.6939** |
| Frozen MiniLM + statistics | 2.3167 ± 0.0060 | 2.3124 ± 0.0085 | 0.7299 ± 0.0089 | 0.6861 ± 0.0110 |
| Fine-tuned top 2 layers + statistics | 2.3100 ± 0.0123 | 2.3039 ± 0.0139 | 0.7233 ± 0.0106 | 0.6814 ± 0.0043 |

| Comparison (all test; 95% interval) | ΔMAE | Δmacro-F1 |
|---|---:|---:|
| Fine-tuned − frozen | −0.0067 [−0.0145, +0.0007] | −0.0066 [−0.0212, +0.0152] |
| Frozen − statistics | +0.0209 [+0.0078, +0.0346] (worse) | −0.0011 [−0.0362, +0.0251] |
| Fine-tuned − statistics | +0.0142 [+0.0013, +0.0284] (worse) | −0.0077 [−0.0314, +0.0143] |

On the unseen events, fine-tuned − frozen is ΔMAE −0.0085 [−0.0230, +0.0037] and
Δmacro-F1 −0.0047 [−0.0291, +0.0420]. Fine-tuning is slightly better than the frozen
encoder for regression and slightly worse for classification, and every fine-tuned −
frozen interval includes zero. Neither encoder beats linear statistics. On all test events both are
significantly worse for regression (on the unseen events, only the frozen encoder's
interval excludes zero), and neither differs significantly for classification.

Outputs: `outputs/final_test/finetune/` (`summary.json`, per-task test predictions and
the scoring script `finetune_test.py`). Reproduce from the repository root with
`uv run --extra models python outputs/final_test/finetune/finetune_test.py --output <new directory>`.

## Against the stated expectations

| Expectation (from validation) | Test outcome |
|---|---|
| Statistics beat baselines | ✅ Both tasks, both populations |
| Language beats baselines, but not statistics | ✅ Every language-only point estimate beats the baseline. All intervals exclude zero except the neural mean-pool language-only regression [−0.047, +0.010]. None approaches statistics |
| Statistics + language ≈ statistics | ✅ Mostly. Language gives small, consistent improvements (MAE −0.005; macro-F1 +0.004 to +0.014), slightly larger than on validation. Only Stats + MiniLM regression (all test) excludes zero, narrowly; unseen classification sits at the boundary |
| Attention ≈ mean pooling | ✅ All intervals include zero |
| Forward ≈ random-matched | ✅ All intervals include zero |
| (Not stated) neural vs. linear | Tuned MLP with statistics is **worse** than linear statistics for regression (+0.018 MAE) and not significantly different for classification |

## Interpretation

The test reproduces the validation conclusions. Scoring statistics with player
history carry most of the predictable signal. Interview language alone predicts
better than chance, with TF-IDF stronger than frozen MiniLM. Combined with
statistics, it gives at most a small, borderline improvement. Forward-looking
segments are not more informative than size-matched random segments, and learned
attention is no better than mean pooling. The absolute errors are larger on test
than on validation (statistics MAE 2.296 vs. 2.084): the test events are noisier,
but the model ranking is unchanged.

Nineteen paired comparisons were pre-registered per population and no correction was
applied. The one interval that excludes zero for adding language should be read
as weak evidence. asap:145128, a known round-timing conflict, is in the test
split and was left unchanged ([limitations](limitations.md)).
