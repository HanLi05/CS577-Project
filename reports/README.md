# Experiment index

Start with [the 2015–2025 results](history_2025.md). New experiments use the
[modeling guide](../models/README.md) and [active configs](../models/configs/README.md).
Published results below remain tied to their original cohorts and settings.

## Current study: 2015–2025

**11,874 examples, 300 events, 2013–2025 scoring history.** All comparisons use
validation data. History improves regression; text adds little beyond statistics
plus history, and learned attention has no consistent advantage over mean pooling.

| Comparison | Active recipe / option | Results |
|---|---|---|
| Linear next-round regression | `regression.json`; current vs. current-history statistics | [Regression](history_2025.md#regression) |
| Improvement classification | `classification.json`; same feature comparison | [Classification](history_2025.md#classification) |
| Mean pooling vs. attention | `attention_regression.json`, `attention_classification.json`; answers or Q&A | [Attention](history_2025.md#frozen-segment-mean-pooling-versus-attention) |
| Attention-guided answer deletion and qualitative errors | Fixed saved regression checkpoints; top/bottom/random/length controls | [Ablation and case analysis](attention_ablation.md) |
| Scheduling screen | `--tournament-filter all` or `screened` on the same recipe | All/screened columns in the tables above |
| Independent text/statistics blend | `python -m models.blend` on matching runs | [Blending](history_2025.md#independent-qa-tf-idf-blending) |
| Tuned neural models; statistics vs. language vs. combined (exps. 1, 4) | `mlp_regression.json`, `mlp_classification.json`; `--statistics-feature-set none` | [Tuning](mlp_tuning.md) |
| Attention weights, residuals, text coefficients | `python -m models.interpret` | [Interpretability](interpretability.md) |
| Frozen vs. fine-tuned encoder (exp. 5) | `finetune_regression.json`, `finetune_classification.json` | [Fine-tuning](finetune.md) |
| Joint-target fine-tuning pilot (exp. 5) | `python -m models.finetune_joint`; distinct single-seed setup | [Pilot comparison](interview_language_followup.md#supervised-minilm-fine-tuning) |
| Forward-looking vs. retrospective language, size-matched control, category removal, tagger accuracy (exp. 6) | `forward_regression.json`, `forward_classification.json`; TF-IDF and MiniLM | [Forward-looking](forward_looking.md) |
| Forward/non-forward text and category removal (exp. 6, earlier) | TF-IDF variants of `forward_regression.json` and `forward_classification.json` | [Language follow-up](interview_language_followup.md#forward-looking-text-and-the-player-specific-control) |
| Forward-looking extractor audit (exp. 6) | Frozen rule tags vs. LLM semantic labels; original training snapshot | [LLM-assisted audit](forward_llm_audit.md) |
| Player-specific language control (exp. 7) | Any recipe with `--shuffle-scope event_round --shuffle-seed N` | [Player shuffle](player_shuffle.md) |
| Timing errors and other known limitations | — | [Limitations](limitations.md) |
| Final held-out test, run once (frozen spec) | `models/configs/final/`; `python -m models.final_test` | [Final test](final_test.md) ([spec](../docs/superpowers/specs/2026-12-06-final-test-design.md)) |
| Completed-round diagnostics | `control_relative.json`, `control_strokes.json`, `control_shuffled.json` | [Controls](history_2025.md#completed-round-diagnostic-controls) |

Recipes live in `models/configs/`. The default is every year from 2015 through
2025; use `--years 2015 2018 2022 2025` or an inclusive start/end range.
Changing years changes both training and validation populations; absolute metric
changes do not isolate a benefit from additional training data.

## Earlier studies

| Study | Cohort / evaluation | Reports |
|---|---|---|
| Player history and language | 2015–2020; 6,795 examples, validation | [Player history](player_history.md), [tournament screening](tournament_screening.md) |
| Original baselines | 2015–2020; 6,798 examples, previously explored test split | [Summary](experiment_summary.md), [regression](regression.md), [classification](binary.md), [attention](attention.md), [fusion](fusion_qa.md), [controls](control.md) |
| Data quality | Known interview timing/label issues | [Data audit](data_audit.md) |
| Local rebuild | 2026-12-04/05 re-collection; reproduction checks and new artifact hashes | [Rebuild note](rebuild_2026_12_05.md) |
| Implementation validation | Historical model consolidation checks | [Consolidation checks](consolidation_checks.md) |
| Remote branch integration | Preserved methods, source commits and integration checks | [Integration record](remote_integration.md) |

Exact recipes and input paths are in the [config archive](../models/configs/archive/README.md);
commands are in [historical reproduction](../models/HISTORICAL.md). Generated
artifacts are local and ignored by Git. New runs write a config, selection audits,
predictions, metrics, and `REPORT.md` under `outputs/runs/`.

These are exploratory results: validation is reused for model selection, the old
test split has been inspected, and known timing errors remain. The scheduling
screen is a heuristic. None of these reports establishes an untouched final evaluation.
