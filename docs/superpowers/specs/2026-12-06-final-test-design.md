# Final held-out test evaluation (proposal: "evaluate selected models on the test set")

Written 2026-12-06, **before any 2015–2025 test prediction, label or metric was
produced**. Every model, setting and comparison below was fixed from validation
results only (reports `history_2025`, `mlp_tuning`, `finetune`, `forward_looking`,
`player_shuffle`). The test set is evaluated once. Its results do not feed back
into any choice.

## Test set

- The preserved event-grouped test split of
  `outputs/datasets/2015_2025_history_v1`: 30 events, 1,059 regression rows; the
  post-round rows are the classification set.
- **Primary population:** all 30 test events.
- **Secondary population:** the 12 test events from 2021–2024. Earlier studies
  covered 2015–2020 only, so no previous run produced predictions or metrics for
  these events. They are the only test rows that are truly unseen. The 18
  2015–2020 test events were inspected in historical work
  ([experiment summary](../../../reports/experiment_summary.md)).

## Training procedure (unchanged from development)

Models are fitted on the training split. Ridge/logistic regularization,
classification thresholds and neural early stopping are selected on validation,
exactly as in the development runs. **No refit on train+validation**, so the
evaluated models are the same procedure that produced the validation results.
Settings come from the active recipes:
- statistics: current+history
- tournament filter: all
- years: 2015–2025
- lexicon: `forward_lexicon_v1`
- tuned neural settings: from `mlp_*.json`

## Frozen configurations (`models/configs/final/`)

| Config | Contents |
|---|---|
| `linear_regression.json`, `linear_classification.json` | constant/majority baselines; `statistics`; `tfidf_qa`, `combined_tfidf_qa`; `bert_answers`, `combined_bert_answers`; `@forward`, `@nonforward`, `@random_matched` for `tfidf_qa` and `bert_answers`; `combined_tfidf_qa@forward`, `combined_bert_answers@forward` |
| `mlp_regression.json`, `mlp_classification.json` | Tuned MLP (mean pooling) and attention, statistics + MiniLM answers, seeds 42–44 |
| `mlp_language_regression.json`, `mlp_language_classification.json` | The same neural models, language-only (`statistics_feature_set: none`) |

Excluded, based on validation:
- **Fine-tuned encoder:** worse than frozen (experiment 5).
- **Q&A MiniLM, scaled variants, category ablations, screened mode:** secondary,
  and none was better on validation.
- **Shuffle controls:** these are diagnostics, not candidate models.

## Pre-registered comparisons

Each is reported with a 95% event-clustered bootstrap interval over test events,
paired on identical rows, with 2,000 resamples (seed 42). Regression uses MAE and
classification uses macro-F1. ROC-AUC, RMSE and accuracy are reported as
secondary metrics.

1. Statistics vs. constant/majority baseline.
2. Language only (`tfidf_qa`, `bert_answers`, neural language-only) vs. baseline (experiment 1).
3. Statistics + language (`combined_tfidf_qa`, `combined_bert_answers`, MLP, attention) vs. statistics alone (experiments 1–2).
4. Attention vs. mean pooling, matched settings (experiment 4).
5. Forward vs. non-forward vs. size-matched random subsets (experiment 6).

Neural results are the mean ± SD over three seeds. Their intervals bootstrap the
seed-mean metric.

**Validation expectations, stated in advance:**
- Statistics beat the baselines.
- Language beats the baselines but not statistics.
- Statistics + language ≈ statistics.
- Attention ≈ mean pooling.
- Forward ≈ random-matched.

## Guard (`python -m models.final_test`)

- `freeze` records the sha256 of every final config in
  `models/configs/final/FREEZE.json` and refuses to overwrite it.
- `run` checks that each config still matches its frozen hash and has
  `development_only: false`. It writes `outputs/final_test/LOCK.json`, marking each
  config `started` before training and `completed` after. A completed config is
  never rerun. A `started` config may be retried only if its run produced no
  `predictions.csv` (a crash before any test output).
- `summarize` reads the completed runs and writes `summary.json` and
  `summary.md` for both populations.

## Known limitations, stated in advance

- **Interview timing:** rounds are assigned from interview dates.
  - Three confirmed conflicts (asap:111364, asap:120596, asap:145128) give the
    wrong target round. Any of them in the test split is reported, not removed.
  - Date-to-round mapping can still be wrong for weather delays and time zones.
  - The scheduling screen is a heuristic, and the screened mode changed
    validation results only marginally.
- **Partially seen test set:** 18 of the 30 test events were previously
  inspected, hence the secondary 12-event population.
- **Small test sets:** with 30 and 12 events, the intervals are wide.
