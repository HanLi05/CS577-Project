# Historical player statistics: development comparison

Completed 2026-12-02 on `feature/player-history`, based on `feature/golf-models` at `88498fa`. Implementation and artifact revision: `8feb2292f87cd088560216716495ca5d4ee2d407`.

Adding prior-tournament scoring history reduced validation regression MAE from **2.2373 to 2.1701 strokes** (0.0672 strokes, 3.0%) on the same 589 interviews. Both pre-tournament and post-round MAE improved. Classification macro-F1 and ROC-AUC decreased slightly. Adding the fixed full-interview answer representation did not improve either statistical baseline on the principal metrics. These are validation-selected development results; they do not establish final generalization or prove language has no predictive information.

## Cohort and comparison

The exact earlier 6,798-example artifact was unavailable locally. Following the approved fallback, this experiment built one new **6,795-example, 177-event** cohort from the available 2015–2020 inputs and reran every baseline on it. Differences from older published results cannot be attributed to history. The base snapshot inherits existing interview-round assignments and their known errors; it is not a corrected final dataset.

The saved seed-42 random event-grouped split contains 141 training events, 18 validation events, and 18 test events. Enrichment preserves every original example ID, row order, target, current feature, interview, score file, and split. The eight runs use only training and validation rows. The 540 saved test rows remain in the snapshot for preservation and identity checks; no test predictions, exported test labels, or test metrics were produced. No later-year model outcomes were inspected.

| Split | Pre-tournament | Post-round | Total |
|---|---|---|---|
| train | 962 | 4704 | 5666 |
| validation | 94 | 495 | 589 |
| test | 91 | 449 | 540 |

Ridge predicts next-round strokes relative to the field. Logistic regression uses the existing post-round improvement label: next-round relative score strictly below the current relative score, with the existing 1e-9 tie tolerance. Both text variants use frozen `sentence-transformers/all-MiniLM-L6-v2` answer embeddings at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`: chunk means within segments, equal segment means per interview, and training-fitted scaling. There was no representation, window, or architecture search.

The fixed Ridge alpha grid is `[0.01, 0.1, 1, 10, 100, 1000, 10000, 100000]`; selection minimizes validation MAE. Logistic C is `[0.01, 0.1, 1, 10, 100]`, with thresholds 0.05–0.95 in 0.05 steps; selection follows the existing macro-F1/AUC/C/threshold tie-breaking. Imputation, scaling, and model parameters use training rows only. No train-plus-validation refit was performed.

## Validation results

Regression metrics are in strokes; lower is better. Pre-tournament n=94; post-round n=495; overall n=589, across 18 events.

| Features | All MAE | All RMSE | Pre MAE | Pre RMSE | Post MAE | Post RMSE | Alpha |
|---|---|---|---|---|---|---|---|
| Current statistics | 2.2373 | 2.7952 | 2.4967 | 3.0696 | 2.1880 | 2.7400 | 0.01 |
| Current + history | 2.1701 | 2.7252 | 2.4136 | 3.0607 | 2.1239 | 2.6567 | 0.01 |
| Current + text | 2.2466 | 2.7991 | 2.5482 | 3.1140 | 2.1893 | 2.7352 | 100000 |
| Current + history + text | 2.2133 | 2.7671 | 2.4857 | 3.0943 | 2.1616 | 2.7005 | 10000 |

The training-mean constant has validation MAE 2.2440 and RMSE 2.8032. Adding history to current statistics improves MAE by 0.0672 overall, 0.0831 pre-tournament, and 0.0642 post-round. Adding text increases MAE by 0.0093 over current statistics and by 0.0432 over current-plus-history. History still reduces MAE by 0.0333 within the text-based comparison. The selected Ridge values at the grid edges were retained without expanding the experimental budget.

Classification uses 495 post-round validation interviews: 103 improved and 392 did not (20.81% improved). Training has 1,072 improved of 4,704. Higher macro-F1/AUC is better; lower log loss/Brier is better.

| Features | Macro-F1 | ROC-AUC | Accuracy | Log loss | Brier | C | Threshold |
|---|---|---|---|---|---|---|---|
| Current statistics | 0.7980 | 0.8876 | 0.8707 | 0.3479 | 0.1062 | 0.01 | 0.3500 |
| Current + history | 0.7832 | 0.8859 | 0.8566 | 0.3249 | 0.1008 | 1 | 0.3500 |
| Current + text | 0.7453 | 0.8445 | 0.8364 | 0.3814 | 0.1196 | 0.1 | 0.4000 |
| Current + history + text | 0.7461 | 0.8526 | 0.8162 | 0.3732 | 0.1178 | 0.1 | 0.3000 |

Adding history changes macro-F1 by −0.0148 and ROC-AUC by −0.0017, while improving probability log loss and Brier score. Adding text changes macro-F1/AUC by −0.0527/−0.0432 over current statistics and −0.0370/−0.0333 over current-plus-history. History changes the text model by +0.0008 macro-F1 and +0.0081 AUC. Thus history strengthens the numeric regression baseline, while this bounded classification comparison is mixed.

Validation was also used to select regularization and classification thresholds. These paired point differences have no independent-test or statistical-significance interpretation; no confidence intervals were calculated. The validation cohort has only 18 event groups.

## Historical information policy

The corpus uses complete full-field regulation rounds, including players and events with no interviews. Each round score is strokes minus that event-round's complete-player field mean. Exact duplicate hole records are deduplicated; conflicting records fail. Incomplete rounds, nonstandard formats, multi-course events without adjustment, and insufficient metadata are excluded or quarantined.

The 2013–2020 inventory has **394 events: 287 included, 83 excluded, and 24 pending**. The exclusions are 44 events without source scores, 31 multi-course events, and 8 format exceptions; the 24 pending events lack sufficient single-course evidence. The resulting corpus has **111,671 complete player-rounds**; 335 incomplete rounds were omitted. After excluding all validation/test source events, the reference pool has 99,937 rounds in 258 events. Applying player/date cutoffs uses 73,193 distinct player-rounds from 256 events across the prediction examples.

| Calendar year | Included events | Complete player-rounds |
|---|---|---|
| 2013 | 40 | 15,853 |
| 2014 | 39 | 15,321 |
| 2015 | 38 | 14,849 |
| 2016 | 40 | 15,579 |
| 2017 | 38 | 14,834 |
| 2018 | 24 | 8,915 |
| 2019 | 40 | 15,564 |
| 2020 | 28 | 10,756 |

The 2013–2014 warm-up contributes 79 events and 31,174 rounds to the source corpus. At least one warm-up round is available to 6,028 prediction examples. Warm-up rounds can contribute to available-history counts even when they have fallen outside the last-8/last-50 windows.

The six numeric columns are the last-8 and last-50 mean relative scores, sample standard deviation over up to 50 rounds (`ddof=1`), total eligible prior-round count, and explicit missing-mean/missing-variability flags. All-zero-history players remain. Missing continuous values use training medians; entirely missing training columns use a stable zero computational fallback with missingness flags. Counts describe this filtered source, not complete career records.

A source event must finish strictly before `min(interview_date, current_event_start_date)`. Current-event rounds never enter history. Because the existing split is random rather than chronological, every source event assigned validation or test is excluded for all examples, including later training examples. Other eligible score-only events remain available. This deliberately conservative reference policy can be revisited for a future chronological evaluation.

Source eligibility is checked against cached ESPN final-event metadata: completed status, individual Medal competitors, one 18-hole course, and agreeing end dates. `date_status=verified` means provider-record agreement under this policy, not an independent audit of every weather delay or player completion timestamp. Provider errors remain possible.

One known date error is corrected in the new history-specific policy: the 2018 HSBC Champions began October 25, not the provider's October 24. The [official PGA TOUR event page](https://www.pgatour.com/tournaments/2019/world-golf-championships-hsbc-champions/R2019489) records October 25–28. The override preserves the original provider date and both evidence sources. It changes 18 interview cutoffs, but no source event finished on October 24, so all six predictors and all model predictions remain exactly unchanged. Inherited interview-round/target assignments remain untouched.

## Coverage and short histories

Overall, 6,644 of 6,795 examples (97.78%) have eligible prior history. All 151 examples without history are retained. Coverage below describes the frozen cohort, including saved test membership; it does not report test outcomes.

| Year | Examples | With history | Without history | Median prior rounds |
|---|---|---|---|---|
| 2015 | 1578 | 1542 | 36 | 146 |
| 2016 | 1258 | 1238 | 20 | 186 |
| 2017 | 1115 | 1094 | 21 | 235 |
| 2018 | 1047 | 1012 | 35 | 261 |
| 2019 | 1009 | 978 | 31 | 290 |
| 2020 | 788 | 780 | 8 | 337 |

| Interview stage | Examples | With history | Without history | Median prior rounds |
|---|---|---|---|---|
| post | 5648 | 5528 | 120 | 193 |
| pre | 1147 | 1116 | 31 | 199 |

Validation regression MAE by available-history group:

| Prior rounds | Full-cohort n | Validation n | Current statistics | Current + history | Current + text | Current + history + text |
|---|---|---|---|---|---|---|
| 0 | 151 | 5 | 4.2444 | 3.0739 | 4.1414 | 3.7844 |
| 1–7 | 165 | 5 | 2.9474 | 2.4792 | 2.9572 | 2.8517 |
| 8–49 | 506 | 41 | 2.3334 | 2.4267 | 2.3972 | 2.4556 |
| 50+ | 5973 | 538 | 2.2047 | 2.1393 | 2.2109 | 2.1743 |

Validation classification by history group (each model cell is macro-F1 / ROC-AUC):

| Prior rounds | Validation n | Current statistics | Current + history | Current + text | Current + history + text |
|---|---|---|---|---|---|
| 0 | 5 | 0.3750 / — | 0.5000 / — | 0.5000 / — | 0.5000 / — |
| 1–7 | 4 | 0.4286 / — | 0.4286 / — | 0.4286 / — | 0.4286 / — |
| 8–49 | 35 | 0.8833 / 0.8733 | 0.9362 / 0.9000 | 0.8087 / 0.9200 | 0.8583 / 0.9867 |
| 50+ | 451 | 0.7994 / 0.8934 | 0.7759 / 0.8831 | 0.7423 / 0.8403 | 0.7393 / 0.8449 |

The 0 and 1–7 groups are too small for robust conclusions. Their classification subsets contain only non-improved examples, so AUC is undefined; macro-F1 retains both class labels. A zero-history prediction can still change because the augmented model learns missingness effects and refits all coefficients.

## Artifacts and reproducibility

All paths are relative to this worktree. Data, embeddings, and fitted runs are local ignored artifacts; source, policy, configs, tests, and this report are versioned. Existing artifacts refuse overwrite.

| Artifact | Path |
|---|---|
| Parent cohort | `outputs/datasets/2015_2020_history_base` |
| Final source corpus | `outputs/history/2013_2020_v2` |
| Final enriched snapshot | `outputs/datasets/2015_2020_history_v2` |
| Frozen answer cache | `outputs/embeddings/2015_2020_history_v2` |
| Eight run directories | `outputs/runs/history_{regression|classification}_{current|extended|current_text|extended_text}_v2` |
| Eight configs | `models/configs/history_{task}_{variant}.json` |

Each run stores config/input hashes, library versions, validation tuning trials, predictions, metrics, and fitted transforms/models. Corpus and snapshot manifests include raw source hashes, the policy hash, parent hashes, the code revision, and the temporal/reference policies. The v2 snapshot adds a per-example audit (cutoff, round count, nullable latest completion date), covering all 6,795 examples, plus 1,372,517 per-source-round provenance rows.

The v1 artifacts are preserved. V2 changes audit evidence and the known local-date override; `prediction_dataset.parquet`, interviews, and saved splits are byte-identical to v1. The v1 embedding NPZ and metadata were copied unchanged to the fresh v2 cache only after the normal loader validated all v2 input hashes and interview order. No cache metadata was rewritten and no hash check was bypassed. All eight v2 prediction files exactly reproduce v1.

Recorded SHA-256 values:

| File | SHA-256 |
|---|---|
| outputs/history/2013_2020_v2/manifest.json | `dd2d8f6ff386e292b42d2ce2daaef41065aa9bcc3ac66d99ea52adaf510774e9` |
| outputs/history/2013_2020_v2/events.csv | `e8353b8e6c59a7f9866172638d9dae6a04586ce6906d19553422209a98bf22c3` |
| outputs/datasets/2015_2020_history_v2/manifest.json | `3d69a2186909e34efbc86d12d280b6650cc52eec8ded9e07ab97d97dd27c85ec` |
| outputs/datasets/2015_2020_history_v2/prediction_dataset.parquet | `5aae2a43b46ea22a742c44153dd9617d3803886ac030c5cde74844ab58519334` |
| outputs/datasets/2015_2020_history_v2/history_example_audit.parquet | `7083020145d0dd364aaeaceba55cd82914937da8a4e8dff966f5f4e4c86565e0` |
| outputs/datasets/2015_2020_history_v2/event_splits.csv | `206815b0665b6d2a33e6279da5066ad6faf3bcfa595a4742ba5c2ee900204d4f` |
| outputs/embeddings/2015_2020_history_v2/answers.npz | `0b706886a4ab6ec9174323b2e5d1ebaded5e072183007eaf89ee8ff5d6aaa90e` |

The available source inputs were copied into `outputs/source_inputs/`; the parent manifest records their hashes. Commands used for corpus/snapshot construction and the final runs:

```bash
.venv/bin/python -m models.dataset \
  --interviews outputs/source_inputs/dataset.parquet \
  --scores outputs/source_inputs/scores.parquet \
  --eligibility outputs/source_inputs/pga_events.csv \
  --start-year 2015 --end-year 2020 --seed 42 \
  --output outputs/datasets/2015_2020_history_base

.venv/bin/python -m models.history_sources \
  --start-year 2013 --end-year 2020 --events data/decisions/history_events.csv \
  --offline --output outputs/history/2013_2020_v2

.venv/bin/python -m models.history \
  --snapshot outputs/datasets/2015_2020_history_base \
  --history outputs/history/2013_2020_v2 \
  --output outputs/datasets/2015_2020_history_v2

for task in regression classification; do
  for variant in current extended current_text extended_text; do
    .venv/bin/python -m models.train \
      --config "models/configs/history_${task}_${variant}.json"
  done
done
```

On a fresh checkout, follow [the modeling README](../models/README.md#historical-player-statistics) to populate the annual cache and encode answers directly for the new snapshot. To repeat locally, choose fresh output names and update the configs or CLI overrides. The checked policy is an input; regenerating provider proposals must preserve the documented official-date override.

## Verification and limits

All **184 tests pass**, including hand-calculated windows/variance, score-only player histories, future/current/held-out score perturbations, missing-history retention, train-only transformations, embedding identity, snapshot preservation, and development-only exports. Fourteen new regression cases reproduced the final review findings before the fixes and passed afterward. Mandatory parent files are checked up front; parent/corpus hashes are frozen before reads and rechecked with copied-file hashes before publication.

The final check uses `uv run --offline --locked --extra models --extra dev pytest -q` against the locked environment (NumPy 2.5.4, pandas 3.1.0, scikit-learn 1.5.2). `git diff --check` also passes.

Independent artifact checks confirmed original-column equality, unchanged parent files/splits, one audit row per example, exact agreement between audit counts/latest dates and source provenance, zero cutoff violations, zero validation/test source events, identical IDs/labels/splits across each four-way comparison, and no test rows or metrics in any run. The original main-worktree input hashes and user edits remain unchanged.

The work remains exploratory because interview timing/target errors are inherited, provider final dates are not an exhaustive disruption audit, source coverage excludes several event types, and validation has been reused for selection. Whole-event disruption exclusions and a new untouched final evaluation remain separate work. Forward-looking text extraction, the player-shuffle control, and fine-tuning are outside this historical-baseline milestone.

The implementation decisions were to use an ignored isolated worktree to preserve the dirty main checkout; accept provider-final metadata with uncertainty explicitly documented; use one new cohort because the historical artifact was absent; and correct the known HSBC date only in new history evidence. These choices respectively preserve local work, leave residual source-date risk, prevent direct comparisons to older published metrics, and leave inherited labels unresolved. All final review findings were addressed; none were deferred.
