# Historical player statistics: development comparison

For the expanded 2015–2025 cohort and 2013–2025 scoring-history reruns, see [history_2025.md](history_2025.md). The results below preserve the earlier experiment.

Completed 2026-12-02 on `feature/player-history`, based on `feature/golf-models` at `88498fa`. Implementation and artifact revision: `8feb2292f87cd088560216716495ca5d4ee2d407`.

Adding prior-tournament scoring history reduced validation regression MAE from **2.2373 to 2.1701 strokes** (0.0672 strokes, 3.0%) on the same 589 interviews. Both pre-tournament and post-round MAE improved. Classification macro-F1 and ROC-AUC decreased slightly. The initial fixed answer-embedding comparison did not improve either statistical baseline on the principal metrics. The expanded language-method comparison below finds small, mixed incremental effects from TF-IDF and frozen MiniLM features, and no advantage from learned attention over mean pooling. These are validation-selected development results; they do not establish final generalization or prove language has no predictive information.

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
| Initial history run directories (8) | `outputs/runs/history_{regression|classification}_{current|extended|current_text|extended_text}_v2` |
| Initial history configs (8) | `models/configs/archive/2015_2020/history_{task}_{variant}.json` |
| Expanded language/attention configs (12) | `models/configs/archive/2015_2020/history_language_*.json` and `models/configs/archive/2015_2020/history_attention_*.json` |
| Expanded language/attention runs (12) | `outputs/runs/history_language_{task}_{current|extended}_v1` and `outputs/runs/history_attention_{task}_{answers|qa}_{current|extended}_v1` |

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
      --config "models/configs/archive/2015_2020/history_${task}_${variant}.json"
  done
done
```

On a fresh checkout, follow [the modeling guide](../models/README.md#prepare-data) for the preparation workflow (using the 2013–2020 source range and policy above) to populate the annual cache and encode answers directly for the new snapshot. To repeat locally, choose fresh output names and update the configs or CLI overrides. The checked policy is an input; regenerating provider proposals must preserve the documented official-date override.

## Verification and limits

The history-only milestone passed all **184 tests** at that point, including
hand-calculated windows/variance, score-only player histories, future/current/
held-out score perturbations, missing-history retention, train-only
transformations, embedding identity, snapshot preservation, and development-only
exports. Fourteen regression cases reproduced the final review findings before
the fixes and passed afterward. The expanded experiment work subsequently added
tests; the current full suite passes 218 tests. Mandatory parent files are
checked up front; parent/corpus hashes are frozen before reads and rechecked
with copied-file hashes before publication.

The final check uses `uv run --offline --locked --extra models --extra dev pytest -q` against the locked environment (NumPy 2.5.4, pandas 3.1.0, scikit-learn 1.5.2). `git diff --check` also passes.

Independent artifact checks confirmed original-column equality, unchanged parent files/splits, one audit row per example, exact agreement between audit counts/latest dates and source provenance, zero cutoff violations, zero validation/test source events, identical IDs/labels/splits across each four-way comparison, and no test rows or metrics in any run. The original main-worktree input hashes and user edits remain unchanged.

The work remains exploratory because interview timing/target errors are inherited, provider final dates are not an exhaustive disruption audit, source coverage excludes several event types, and validation has been reused for selection. Whole-event disruption exclusions and a new untouched final evaluation remain separate work. Forward-looking text extraction, the player-shuffle control, and fine-tuning are outside this historical-baseline milestone.

The implementation decisions were to use an ignored isolated worktree to preserve the dirty main checkout; accept provider-final metadata with uncertainty explicitly documented; use one new cohort because the historical artifact was absent; and correct the known HSBC date only in new history evidence. These choices respectively preserve local work, leave residual source-date risk, prevent direct comparisons to older published metrics, and leave inherited labels unresolved. All final review findings were addressed; none were deferred.

## Expanded language-method comparison

Completed 2026-12-02 on the same `2015_2020_history_v2` cohort and saved seed-42
splits. This supplements, rather than replaces, the initial eight-run history
comparison above. It evaluates the `all` tournament mode; the separate heuristic
screening comparison is reported in [tournament_screening.md](tournament_screening.md).

The linear models compare statistics alone and each existing language representation
alone or concatenated with statistics: answer-only and Q&A TF-IDF, plus frozen
MiniLM answer and Q&A embeddings. MiniLM representations are tested both raw and
with training-fitted coordinate scaling. Ridge alpha and logistic C/threshold are
selected on validation using the existing grids. The Q&A cache was encoded at the
same frozen model revision (`all-MiniLM-L6-v2`,
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`), yielding 72,903 chunks across
65,223 answer segments. The attention runs compare uniform mean pooling with
learned attention over those same frozen answer or Q&A segment vectors; both use
the same numeric inputs, MLP head, architecture, validation early stopping, and
seeds 42, 43, and 44. Attention updates its segment aggregator and prediction
head, **not** the MiniLM encoder.

Every representation is compared with current-event statistics and then with
current-event statistics plus history. TF-IDF vocabulary/IDF and numeric/embedding
scalers are fitted on training rows only. All configurations use
`development_only=true`: only 5,666 regression or 4,704 classification training
rows and the corresponding 589 or 495 validation rows enter fitting, predictions,
and reports. Classification remains post-round only (1,072/4,704 improved in
training; 103/495 in validation). The saved 540 test examples remain outside all
new run outputs. IDs, labels, and splits were verified identical across matched
feature sets and model families; pure language-only predictions were exactly
invariant to the history setting. The statistics-only predictions exactly
reproduce the earlier history-v2 baseline.

### Linear validation results

Regression reports MAE/RMSE in strokes; lower is better. The final column is the
change in MAE from adding history to that same model input.

| Model input | Current statistics | Current + history | History Δ MAE |
|---|---:|---:|---:|
| Statistics only | 2.2373 / 2.7952 | 2.1701 / 2.7252 | -0.0672 |
| Statistics + TF-IDF answers | 2.2163 / 2.7747 | 2.1732 / 2.7289 | -0.0431 |
| Statistics + TF-IDF Q&A | 2.2122 / 2.7701 | 2.1683 / 2.7268 | -0.0439 |
| Statistics + MiniLM answers (raw) | 2.2394 / 2.7965 | 2.1753 / 2.7300 | -0.0641 |
| Statistics + MiniLM answers (scaled) | 2.2466 / 2.7991 | 2.2133 / 2.7671 | -0.0333 |
| Statistics + MiniLM Q&A (raw) | 2.2395 / 2.7967 | 2.1770 / 2.7317 | -0.0625 |
| Statistics + MiniLM Q&A (scaled) | 2.2450 / 2.7984 | 2.2160 / 2.7697 | -0.0291 |

Language-only validation MAE was 2.2187 for TF-IDF answers, 2.2142 for TF-IDF
Q&A, 2.2440/2.2469 for raw/scaled MiniLM answers, and 2.2440/2.2452 for
raw/scaled MiniLM Q&A. Thus the strongest combined history result was TF-IDF
Q&A at 2.1683 MAE, only 0.0018 strokes below statistics plus history alone.
Adding history improved MAE for each tested text combination, but the incremental
gain was modest and the best result was selected from multiple validation-tested
variants.

For classification, cells show macro-F1 / ROC-AUC; higher is better.

| Model input | Current statistics | Current + history |
|---|---:|---:|
| Statistics only | 0.7980 / 0.8876 | 0.7832 / 0.8859 |
| Statistics + TF-IDF answers | 0.7940 / 0.8878 | 0.7756 / 0.8858 |
| Statistics + TF-IDF Q&A | 0.7940 / 0.8877 | 0.7778 / 0.8862 |
| Statistics + MiniLM answers (raw) | 0.8004 / 0.8882 | 0.7855 / 0.8873 |
| Statistics + MiniLM answers (scaled) | 0.7453 / 0.8445 | 0.7461 / 0.8526 |
| Statistics + MiniLM Q&A (raw) | 0.7940 / 0.8879 | 0.7727 / 0.8849 |
| Statistics + MiniLM Q&A (scaled) | 0.7699 / 0.8661 | 0.7571 / 0.8679 |

Text-only classification was substantially weaker than statistics: TF-IDF Q&A
was the strongest text-only variant at 0.6128 macro-F1 / 0.7041 ROC-AUC. Adding
history did not consistently improve classification; the best raw MiniLM answer
model remains close to, but does not reliably surpass, the numeric baseline.
Changing MiniLM scaling also changed results, so raw and scaled variants are
reported rather than treating one preprocessing choice as universally better.

### Attention validation results

Attention and mean-pooling results are mean ± population standard deviation over
three seeds, not confidence intervals. Regression cells show MAE / RMSE.

| Text input and pooling | Current statistics | Current + history |
|---|---:|---:|
| Answers, mean pooling | 2.2409 ± 0.0015 / 2.7957 ± 0.0024 | 2.1896 ± 0.0050 / 2.7498 ± 0.0118 |
| Answers, attention | 2.2459 ± 0.0055 / 2.7969 ± 0.0040 | 2.1938 ± 0.0044 / 2.7446 ± 0.0036 |
| Q&A, mean pooling | 2.2389 ± 0.0038 / 2.7963 ± 0.0037 | 2.1957 ± 0.0060 / 2.7505 ± 0.0074 |
| Q&A, attention | 2.2467 ± 0.0045 / 2.7974 ± 0.0039 | 2.1996 ± 0.0093 / 2.7529 ± 0.0068 |

Adding history lowered attention-model regression MAE by roughly 0.04–0.05
strokes, but mean pooling was consistently at least as good as learned attention
on MAE. All four neural regression variants remained behind the matched
statistics-only Ridge model, especially with history.

Classification cells show macro-F1 / ROC-AUC, mean ± standard deviation.

| Text input and pooling | Current statistics | Current + history |
|---|---:|---:|
| Answers, mean pooling | 0.7586 ± 0.0025 / 0.8568 ± 0.0065 | 0.7426 ± 0.0057 / 0.8524 ± 0.0036 |
| Answers, attention | 0.7031 ± 0.0095 / 0.7968 ± 0.0052 | 0.7071 ± 0.0062 / 0.8063 ± 0.0057 |
| Q&A, mean pooling | 0.7612 ± 0.0030 / 0.8512 ± 0.0097 | 0.7437 ± 0.0079 / 0.8332 ± 0.0211 |
| Q&A, attention | 0.6982 ± 0.0186 / 0.7861 ± 0.0288 | 0.7112 ± 0.0005 / 0.8085 ± 0.0028 |

Mean pooling outperformed learned attention on classification across all four
conditions. Adding history slightly raised attention macro-F1/AUC but did not
close the gap to either mean pooling or logistic statistics baselines.

### Interpretation and limits

The strongest consistent finding is that the historical scoring features lower
validation regression error across linear text variants and attention models.
Text provides at most a small additional regression gain beyond current
statistics plus history in these tests. For classification, results are mixed
and favor the numeric logistic baseline overall. Attention did not improve over
its matched mean-pooling control. The expanded comparisons therefore do not
support a broad claim that these language methods improve next-round prediction.

These are exploratory validation comparisons over 18 event groups, with
regularization, thresholds, stopping epochs, and many representation variants
selected on the same validation split. No independent test metrics or confidence
intervals were calculated. Small apparent differences—particularly the
0.0018-stroke best text increment—should not be interpreted as reliable effects.
All MiniLM features remain frozen; supervised encoder fine-tuning, ELMo/RoBERTa,
forward-looking text extraction, and new architecture/window searches were not
part of this implementation. The inherited interview timing and target-label
limitations described above remain unchanged.

## Expanded language methods with tournament screening

Completed 2026-12-02 on the same history-v2 snapshot. This applies the existing
heuristic tournament screen to the expanded linear-language and attention
experiments; it does not change model code, features, or the event policy. The
screened runs used the 12 `history_language_*` and `history_attention_*` configs
with `tournament_filter=screened` and
`data/decisions/pga_tournament_exclusions.csv`.

The policy retains 126 of the snapshot's 177 events and 4,958 of 6,795 examples;
51 events and 1,837 examples are screened out. In the fixed split, training
retains 103 of 141 events and 4,235 of 5,666 rows. Validation retains 11 of 18
events: 326 regression examples, and 280 post-round classification examples
(54 improved, 226 not improved). The 540 test examples remain outside every
run's fitting, predictions, labels, and metrics.

### Matched validation protocol

The all-mode and screened-fit scores below use the **same retained validation
examples**. For the all-mode fit, its existing predictions and validation-
selected settings were held fixed, then scored only on IDs from the screened
validation events. The screened fit was trained on the retained training events
and tuned on the retained validation events. Thus row composition is matched,
but training and tuning populations differ. This follows the comparison protocol
in [the screening report](tournament_screening.md#comparing-fits-on-the-same-retained-validation-examples).

All linear configs fit the statistics-only model, six text-only models, and six
statistics-plus-text models. TF-IDF and MiniLM answer/Q&A variants are included;
MiniLM is evaluated raw and with training-fitted scaling. The tables report
text-only results once because they do not use the history feature block and
were identical in the current and current-plus-history configs. Regression
cells show MAE / RMSE in strokes (lower is better); classification cells show
macro-F1 / ROC-AUC (higher is better).

### Linear validation results

#### Regression

| Model input | All fit, screened rows | Screened fit |
|---|---:|---:|
| Current statistics | 2.2116 / 2.7537 | 2.2093 / 2.7511 |
| Current statistics + history | 2.1712 / 2.7162 | 2.1668 / 2.7080 |
| TF-IDF answers only | 2.2081 / 2.7437 | 2.2153 / 2.7475 |
| TF-IDF Q&A only | 2.2015 / 2.7445 | 2.2136 / 2.7474 |
| MiniLM answers only, raw | 2.2176 / 2.7513 | 2.2181 / 2.7516 |
| MiniLM answers only, scaled | 2.2211 / 2.7559 | 2.2248 / 2.7573 |
| MiniLM Q&A only, raw | 2.2176 / 2.7516 | 2.2181 / 2.7516 |
| MiniLM Q&A only, scaled | 2.2181 / 2.7541 | 2.2202 / 2.7544 |
| Current statistics + TF-IDF answers | 2.2035 / 2.7504 | 2.2085 / 2.7490 |
| Current statistics + TF-IDF Q&A | 2.1969 / 2.7475 | 2.2075 / 2.7489 |
| Current statistics + MiniLM answers, raw | 2.2127 / 2.7531 | 2.2112 / 2.7511 |
| Current statistics + MiniLM answers, scaled | 2.2204 / 2.7558 | 2.2242 / 2.7571 |
| Current statistics + MiniLM Q&A, raw | 2.2126 / 2.7532 | 2.2112 / 2.7510 |
| Current statistics + MiniLM Q&A, scaled | 2.2174 / 2.7539 | 2.2196 / 2.7543 |
| Current statistics + history + TF-IDF answers | 2.1693 / 2.7141 | 2.1670 / 2.7082 |
| Current statistics + history + TF-IDF Q&A | 2.1746 / 2.7282 | 2.1670 / 2.7082 |
| Current statistics + history + MiniLM answers, raw | 2.1711 / 2.7144 | 2.1673 / 2.7082 |
| Current statistics + history + MiniLM answers, scaled | 2.1921 / 2.7334 | 2.2108 / 2.7470 |
| Current statistics + history + MiniLM Q&A, raw | 2.1717 / 2.7159 | 2.1674 / 2.7083 |
| Current statistics + history + MiniLM Q&A, scaled | 2.1916 / 2.7287 | 2.2000 / 2.7360 |

#### Improvement classification

| Model input | All fit, screened rows | Screened fit |
|---|---:|---:|
| Current statistics | 0.7975 / 0.8689 | 0.8007 / 0.8687 |
| Current statistics + history | 0.7611 / 0.8693 | 0.7765 / 0.8716 |
| TF-IDF answers only | 0.6255 / 0.6980 | 0.5985 / 0.6484 |
| TF-IDF Q&A only | 0.6194 / 0.7206 | 0.6225 / 0.7007 |
| MiniLM answers only, raw | 0.5921 / 0.6336 | 0.5896 / 0.6074 |
| MiniLM answers only, scaled | 0.5808 / 0.6347 | 0.5814 / 0.6205 |
| MiniLM Q&A only, raw | 0.6227 / 0.6880 | 0.6228 / 0.6436 |
| MiniLM Q&A only, scaled | 0.6283 / 0.6754 | 0.6260 / 0.6739 |
| Current statistics + TF-IDF answers | 0.7897 / 0.8690 | 0.8007 / 0.8695 |
| Current statistics + TF-IDF Q&A | 0.7897 / 0.8691 | 0.8007 / 0.8691 |
| Current statistics + MiniLM answers, raw | 0.8021 / 0.8696 | 0.8098 / 0.8709 |
| Current statistics + MiniLM answers, scaled | 0.7243 / 0.8343 | 0.7135 / 0.8128 |
| Current statistics + MiniLM Q&A, raw | 0.7897 / 0.8696 | 0.8098 / 0.8709 |
| Current statistics + MiniLM Q&A, scaled | 0.7480 / 0.8582 | 0.7386 / 0.8538 |
| Current statistics + history + TF-IDF answers | 0.7624 / 0.8701 | 0.7662 / 0.8713 |
| Current statistics + history + TF-IDF Q&A | 0.7665 / 0.8699 | 0.7662 / 0.8706 |
| Current statistics + history + MiniLM answers, raw | 0.7655 / 0.8713 | 0.7687 / 0.8719 |
| Current statistics + history + MiniLM answers, scaled | 0.7380 / 0.8503 | 0.7343 / 0.8289 |
| Current statistics + history + MiniLM Q&A, raw | 0.7573 / 0.8700 | 0.7797 / 0.8673 |
| Current statistics + history + MiniLM Q&A, scaled | 0.7486 / 0.8644 | 0.7279 / 0.8613 |

### Attention validation results

Attention and mean-pooling metrics are mean ± population standard deviation
across seeds 42, 43, and 44; these are not event-level confidence intervals.
Regression cells show MAE / RMSE; classification cells show macro-F1 / ROC-AUC.

#### Regression

| Input and pooling | All fit, screened rows | Screened fit |
|---|---:|---:|
| Answers, current statistics, mean pooling | 2.2108 ± 0.0041 / 2.7556 ± 0.0041 | 2.2112 ± 0.0032 / 2.7519 ± 0.0015 |
| Answers, current statistics, attention | 2.2177 ± 0.0037 / 2.7540 ± 0.0043 | 2.2233 ± 0.0059 / 2.7623 ± 0.0072 |
| Answers, current + history, mean pooling | 2.1745 ± 0.0093 / 2.7200 ± 0.0125 | 2.1861 ± 0.0083 / 2.7235 ± 0.0084 |
| Answers, current + history, attention | 2.1713 ± 0.0067 / 2.7145 ± 0.0025 | 2.1966 ± 0.0041 / 2.7381 ± 0.0044 |
| Q&A, current statistics, mean pooling | 2.2081 ± 0.0032 / 2.7520 ± 0.0027 | 2.2086 ± 0.0011 / 2.7518 ± 0.0004 |
| Q&A, current statistics, attention | 2.2198 ± 0.0035 / 2.7604 ± 0.0030 | 2.2187 ± 0.0079 / 2.7607 ± 0.0118 |
| Q&A, current + history, mean pooling | 2.1719 ± 0.0064 / 2.7136 ± 0.0058 | 2.1788 ± 0.0089 / 2.7151 ± 0.0078 |
| Q&A, current + history, attention | 2.1752 ± 0.0068 / 2.7213 ± 0.0048 | 2.1959 ± 0.0036 / 2.7356 ± 0.0042 |

#### Improvement classification

| Input and pooling | All fit, screened rows | Screened fit |
|---|---:|---:|
| Answers, current statistics, mean pooling | 0.7314 ± 0.0027 / 0.8401 ± 0.0096 | 0.7233 ± 0.0018 / 0.8247 ± 0.0041 |
| Answers, current statistics, attention | 0.6699 ± 0.0085 / 0.7812 ± 0.0119 | 0.6660 ± 0.0277 / 0.7702 ± 0.0153 |
| Answers, current + history, mean pooling | 0.7066 ± 0.0078 / 0.8469 ± 0.0021 | 0.7190 ± 0.0071 / 0.8399 ± 0.0026 |
| Answers, current + history, attention | 0.6575 ± 0.0169 / 0.7931 ± 0.0149 | 0.6538 ± 0.0289 / 0.7663 ± 0.0324 |
| Q&A, current statistics, mean pooling | 0.7259 ± 0.0154 / 0.8435 ± 0.0172 | 0.7295 ± 0.0036 / 0.8277 ± 0.0092 |
| Q&A, current statistics, attention | 0.6509 ± 0.0139 / 0.7767 ± 0.0260 | 0.6560 ± 0.0151 / 0.7802 ± 0.0157 |
| Q&A, current + history, mean pooling | 0.7087 ± 0.0021 / 0.8291 ± 0.0221 | 0.7177 ± 0.0133 / 0.8268 ± 0.0049 |
| Q&A, current + history, attention | 0.6601 ± 0.0170 / 0.8056 ± 0.0042 | 0.6761 ± 0.0137 / 0.7976 ± 0.0172 |

### Interpretation and limits

On the matched validation rows, screening/refitting changes regression MAE for
the current-statistics baseline from 2.2116 to 2.2093 and for current statistics
plus history from 2.1712 to 2.1668. The best screened linear history-plus-text
MAE is 2.1670, effectively the same as the statistics-plus-history baseline.
The screen therefore does not reveal a meaningful added regression gain from
these text variants.

For classification, the best screened linear combination is current statistics
plus raw MiniLM answers or Q&A at 0.8098 macro-F1 / 0.8709 ROC-AUC, versus
0.8007 / 0.8687 for current statistics alone. This small validation difference
was selected among many representations and is not confirmatory. Adding history
to the screened statistics baseline lowers macro-F1 to 0.7765 while leaving AUC
similar at 0.8716. Text-only classification remains substantially weaker than
the statistics baseline.

Across the screened attention conditions, mean pooling has lower regression MAE
and higher classification macro-F1/AUC than learned attention. Screened neural
regression also remains behind the screened Ridge statistics-plus-history
baseline. Differences between all-fit and screened-fit models are mixed; the
screen is not a consistent model-performance improvement.

These are exploratory validation results on only 11 retained event groups.
Screened-fit settings were selected on this same validation subset, while the
all-fit settings were selected using the original 18-event validation set and
then evaluated on the matched retained rows. No test predictions or metrics
were created. The event policy is a heuristic screen for potential schedule/
date-mapping risk, not proof that every excluded tournament had an interview
timing error. The seed standard deviations above are not confidence intervals.

The 12 screened run directories are local ignored artifacts named
`outputs/runs/history_language_{task}_{current|extended}_screened_v1` and
`outputs/runs/history_attention_{task}_{answers|qa}_{current|extended}_screened_v1`.
Each includes the config, policy copy and hash, event-selection audit,
validation predictions, and metrics. Reproduce the screened runs with:

```bash
for config in models/configs/archive/2015_2020/history_language_*.json \
              models/configs/archive/2015_2020/history_attention_*.json; do
  name=$(basename "$config" .json)
  uv run --extra models python -m models.train \
    --config "$config" \
    --tournament-filter screened \
    --tournament-exclusions data/decisions/pga_tournament_exclusions.csv \
    --output "outputs/runs/${name}_screened_v1"
done
```
