# History and experiments extended through 2025

Completed 2026-12-03. This development study expands prediction interviews to **2015–2025** and the independent scoring-history corpus to **2013–2025**, retaining the 2013–2014 warm-up. It reruns the established statistical, language, attention, screening, blending and diagnostic comparisons. All reported model results use validation data; no test predictions, exported test labels or test metrics were produced.

## Cohort and split preservation

The new cohort contains **11,874 examples across 300 events**. All 6,795 original examples retain their original columns, labels and split assignments. The 177 original event assignments are preserved; the 123 added events are randomly assigned 99 training / 12 validation / 12 test using seed 42. The resulting split is 240 / 30 / 30 events. These are approximately 80/10/10 event groups, not a chronological split.

The existing supplied tournament screen retains **8,468 examples across 210 events**. Eligibility and the supplied flags are unchanged. A screen flag is a heuristic scheduling exception, not a verified incorrect interview label; an unflagged event is not independently certified clean.

| Year | All events | All examples | Screened events | Screened examples |
|---|---:|---:|---:|---:|
| 2015 | 42 | 1578 | 29 | 1090 |
| 2016 | 35 | 1258 | 20 | 772 |
| 2017 | 30 | 1115 | 23 | 905 |
| 2018 | 26 | 1047 | 19 | 807 |
| 2019 | 26 | 1009 | 21 | 851 |
| 2020 | 18 | 788 | 14 | 533 |
| 2021 | 24 | 1141 | 18 | 874 |
| 2022 | 24 | 1024 | 21 | 935 |
| 2023 | 25 | 998 | 15 | 531 |
| 2024 | 26 | 1025 | 15 | 562 |
| 2025 | 24 | 891 | 15 | 608 |

| Mode | Split | Events | Pre interviews | Post interviews | Total |
|---|---|---:|---:|---:|---:|
| all | train | 240 | 1803 | 8017 | 9820 |
| all | validation | 30 | 171 | 824 | 995 |
| all | test | 30 | 211 | 848 | 1059 |
| screened | train | 174 | 1303 | 6035 | 7338 |
| screened | validation | 15 | 72 | 373 | 445 |
| screened | test | 21 | 115 | 570 | 685 |

Test counts above describe preserved membership only. The old test has been explored in historical work; preserving it does not make it an independent final evaluation.

## Scoring-history coverage

The source inventory contains **643 events: 485 included, 130 excluded and 28 pending**. The added 2021–2025 seasons contribute 249 inventory events: 198 included, 47 excluded and 4 pending. All 394 earlier policy rows, including the 2018 HSBC start-date override, are preserved exactly. The new decisions use the same final-provider metadata checks as the earlier policy, without selecting events by predictive performance.

The corpus contains **188,580 complete player-rounds**. After removing all validation/test source events, the reference pool contains 168,443 rounds in 434 events. It includes eligible scoring events and players without interviews.

| Source year | Included events with scores | Complete player-rounds |
|---|---:|---:|
| 2013 | 40 | 15853 |
| 2014 | 39 | 15321 |
| 2015 | 38 | 14849 |
| 2016 | 40 | 15579 |
| 2017 | 38 | 14834 |
| 2018 | 24 | 8915 |
| 2019 | 40 | 15564 |
| 2020 | 28 | 10756 |
| 2021 | 39 | 15349 |
| 2022 | 40 | 15939 |
| 2023 | 38 | 15091 |
| 2024 | 41 | 15442 |
| 2025 | 40 | 15088 |

The four newly pending events are the 2021 ZOZO Championship and the 2023–2025 PGA TOUR Q-School events: provider metadata did not establish a single 18-hole course. They remain excluded from feature construction. Format and multi-course exclusions retain the original conservative rules.

Features remain the last-8 and last-50 mean field-relative scores, sample standard deviation over up to 50 rounds, available prior-round count, and missingness flags. Only other events completed strictly before the earlier of interview date and current event start contribute. Current-event rounds and every validation/test source event are excluded. The count measures this filtered corpus, not career experience.

| Prediction year | Examples | With prior history | With at least 50 rounds | Median available rounds |
|---|---:|---:|---:|---:|
| 2015 | 1578 | 1542 | 1377 | 146 |
| 2016 | 1258 | 1238 | 1126 | 186 |
| 2017 | 1115 | 1094 | 978 | 235 |
| 2018 | 1047 | 1012 | 903 | 261 |
| 2019 | 1009 | 978 | 865 | 290 |
| 2020 | 788 | 780 | 724 | 337 |
| 2021 | 1141 | 1112 | 989 | 293 |
| 2022 | 1024 | 1004 | 910 | 286 |
| 2023 | 998 | 972 | 863 | 316 |
| 2024 | 1025 | 996 | 889 | 325 |
| 2025 | 891 | 871 | 793 | 382 |

All 275 zero-history examples are retained. Missing continuous features use training-only imputation; missing history is not treated as average performance. The 2015–2020 history features are unchanged for all original examples after expansion.

## Matched linear comparisons

Eight broad linear runs cover both tasks, current versus current-plus-history statistics, and all versus screened events. They subsume the earlier individual numeric/text comparisons, so the narrower configurations were not rerun separately. Every language-only model has identical predictions in the two history conditions, as checked directly.

Ridge uses the original alpha grid 0.01 through 100,000. Logistic regression uses C = 0.01, 0.1, 1, 10, 100 and thresholds 0.05 through 0.95. Vocabulary, IDF, imputation and scaling fit only training rows. Regression selects validation MAE; classification selects validation macro-F1 with the original tie-breaks.

### Regression

Cells are MAE / RMSE in strokes (lower is better).

| Model | All: current | All: + history | Screened: current | Screened: + history |
|---|---:|---:|---:|---:|
| Statistics | 2.1471 / 2.7240 | 2.0837 / 2.6409 | 2.1231 / 2.6528 | 2.0764 / 2.6054 |
| TF-IDF answers only | 2.1199 / 2.6865 | 2.1199 / 2.6865 | 2.1222 / 2.6415 | 2.1222 / 2.6415 |
| TF-IDF Q&A only | 2.1194 / 2.6832 | 2.1194 / 2.6832 | 2.1215 / 2.6424 | 2.1215 / 2.6424 |
| MiniLM answers only, raw | 2.1508 / 2.7152 | 2.1508 / 2.7152 | 2.1304 / 2.6527 | 2.1304 / 2.6527 |
| MiniLM answers only, scaled | 2.1498 / 2.7189 | 2.1498 / 2.7189 | 2.1309 / 2.6533 | 2.1309 / 2.6533 |
| MiniLM Q&A only, raw | 2.1517 / 2.7220 | 2.1517 / 2.7220 | 2.1304 / 2.6526 | 2.1304 / 2.6526 |
| MiniLM Q&A only, scaled | 2.1508 / 2.7181 | 2.1508 / 2.7181 | 2.1317 / 2.6519 | 2.1317 / 2.6519 |
| Statistics + TF-IDF answers | 2.1217 / 2.6910 | 2.0842 / 2.6433 | 2.1199 / 2.6471 | 2.0767 / 2.6055 |
| Statistics + TF-IDF Q&A | 2.1204 / 2.6867 | 2.0842 / 2.6432 | 2.1200 / 2.6480 | 2.0767 / 2.6056 |
| Statistics + MiniLM answers, raw | 2.1470 / 2.7227 | 2.0857 / 2.6439 | 2.1225 / 2.6518 | 2.0769 / 2.6053 |
| Statistics + MiniLM answers, scaled | 2.1484 / 2.7174 | 2.1129 / 2.6753 | 2.1295 / 2.6527 | 2.1049 / 2.6280 |
| Statistics + MiniLM Q&A, raw | 2.1468 / 2.7162 | 2.0865 / 2.6451 | 2.1222 / 2.6512 | 2.0770 / 2.6055 |
| Statistics + MiniLM Q&A, scaled | 2.1495 / 2.7168 | 2.1186 / 2.6814 | 2.1304 / 2.6514 | 2.1128 / 2.6275 |
| Constant baseline | 2.1551 / 2.7289 | 2.1551 / 2.7289 | 2.1304 / 2.6527 | 2.1304 / 2.6527 |

### Classification

Cells are macro-F1 / ROC-AUC (higher is better); classification uses only post-round interviews.

| Model | All: current | All: + history | Screened: current | Screened: + history |
|---|---:|---:|---:|---:|
| Statistics | 0.7750 / 0.8703 | 0.7715 / 0.8748 | 0.7838 / 0.8611 | 0.7675 / 0.8643 |
| TF-IDF answers only | 0.5970 / 0.6594 | 0.5970 / 0.6594 | 0.5945 / 0.6506 | 0.5945 / 0.6506 |
| TF-IDF Q&A only | 0.6177 / 0.7060 | 0.6177 / 0.7060 | 0.6093 / 0.6777 | 0.6093 / 0.6777 |
| MiniLM answers only, raw | 0.5834 / 0.6103 | 0.5834 / 0.6103 | 0.6028 / 0.6482 | 0.6028 / 0.6482 |
| MiniLM answers only, scaled | 0.5751 / 0.6340 | 0.5751 / 0.6340 | 0.6020 / 0.6472 | 0.6020 / 0.6472 |
| MiniLM Q&A only, raw | 0.5987 / 0.6388 | 0.5987 / 0.6388 | 0.6132 / 0.6596 | 0.6132 / 0.6596 |
| MiniLM Q&A only, scaled | 0.5884 / 0.6523 | 0.5884 / 0.6523 | 0.6117 / 0.6630 | 0.6117 / 0.6630 |
| Statistics + TF-IDF answers | 0.7724 / 0.8705 | 0.7740 / 0.8746 | 0.7797 / 0.8605 | 0.7648 / 0.8628 |
| Statistics + TF-IDF Q&A | 0.7724 / 0.8706 | 0.7743 / 0.8770 | 0.7797 / 0.8607 | 0.7648 / 0.8626 |
| Statistics + MiniLM answers, raw | 0.7750 / 0.8704 | 0.7715 / 0.8764 | 0.7838 / 0.8611 | 0.7712 / 0.8635 |
| Statistics + MiniLM answers, scaled | 0.7337 / 0.8458 | 0.7401 / 0.8531 | 0.7176 / 0.8407 | 0.7333 / 0.8504 |
| Statistics + MiniLM Q&A, raw | 0.7740 / 0.8689 | 0.7711 / 0.8750 | 0.7838 / 0.8611 | 0.7764 / 0.8580 |
| Statistics + MiniLM Q&A, scaled | 0.7460 / 0.8494 | 0.7616 / 0.8566 | 0.7205 / 0.8371 | 0.7550 / 0.8457 |
| Constant baseline | 0.4455 / 0.5000 | 0.4455 / 0.5000 | 0.4490 / 0.5000 | 0.4490 / 0.5000 |

### Stage-specific numerical regression

| Mode | Features | Pre MAE / RMSE | Post MAE / RMSE |
|---|---|---:|---:|
| all | current | 2.3157 / 2.9705 | 2.1121 / 2.6699 |
| all | extended | 2.2039 / 2.8677 | 2.0587 / 2.5913 |
| screened | current | 2.2131 / 2.7621 | 2.1057 / 2.6312 |
| screened | extended | 2.2053 / 2.7747 | 2.0516 / 2.5714 |

### Classification balance

| Mode | Split | Post interviews | Improved |
|---|---|---:|---:|
| all | train | 8017 | 1787 |
| all | validation | 824 | 162 |
| screened | train | 6035 | 1357 |
| screened | validation | 373 | 69 |

## Frozen-segment mean pooling versus attention

Sixteen runs compare answer-only/Q&A and current/current-plus-history features under both screening modes and tasks. Each runs mean pooling and attention at seeds 42, 43 and 44. Architecture, learning rate, batch size, maximum 30 epochs and patience 5 are unchanged. MiniLM remains frozen. Cells below are the seed mean ± population standard deviation for validation MAE or macro-F1; all per-seed MAE/RMSE or classification metrics remain in the saved run metadata.

### Attention regression: MAE

| Mode | Representation | Features | Mean pooling | Learned attention |
|---|---|---|---:|---:|
| all | answers | current | 2.1367 ± 0.0056 | 2.1508 ± 0.0087 |
| all | answers | extended | 2.0945 ± 0.0027 | 2.1013 ± 0.0026 |
| all | qa | current | 2.1396 ± 0.0058 | 2.1462 ± 0.0065 |
| all | qa | extended | 2.1012 ± 0.0007 | 2.1060 ± 0.0024 |
| screened | answers | current | 2.1205 ± 0.0100 | 2.1219 ± 0.0040 |
| screened | answers | extended | 2.0909 ± 0.0036 | 2.0952 ± 0.0119 |
| screened | qa | current | 2.1225 ± 0.0028 | 2.1196 ± 0.0037 |
| screened | qa | extended | 2.0910 ± 0.0025 | 2.0883 ± 0.0075 |

### Attention classification: macro_F1

| Mode | Representation | Features | Mean pooling | Learned attention |
|---|---|---|---:|---:|
| all | answers | current | 0.7500 ± 0.0016 | 0.7196 ± 0.0075 |
| all | answers | extended | 0.7450 ± 0.0017 | 0.7255 ± 0.0079 |
| all | qa | current | 0.7472 ± 0.0012 | 0.7157 ± 0.0120 |
| all | qa | extended | 0.7474 ± 0.0059 | 0.7241 ± 0.0043 |
| screened | answers | current | 0.7324 ± 0.0076 | 0.6778 ± 0.0148 |
| screened | answers | extended | 0.7218 ± 0.0039 | 0.6728 ± 0.0110 |
| screened | qa | current | 0.7260 ± 0.0025 | 0.6744 ± 0.0173 |
| screened | qa | extended | 0.7276 ± 0.0103 | 0.6749 ± 0.0097 |

## Independent Q&A TF-IDF blending

Eight blends combine independently regularized statistics and Q&A TF-IDF predictions. Weights (0 to 1, step 0.05) and classification thresholds are selected on validation only. This is a fixed representation comparison, not a search for a new text model.

| Task | Mode | Features | Text weight | Validation MAE / RMSE or macro-F1 / AUC |
|---|---|---|---:|---:|
| regression | all | current | 0.95 | 2.1193 / 2.6836 |
| regression | all | extended | 0.25 | 2.0801 / 2.6377 |
| regression | screened | current | 0.80 | 2.1209 / 2.6430 |
| regression | screened | extended | 0.00 | 2.0764 / 2.6054 |
| classification | all | current | 0.05 | 0.7753 / 0.8704 |
| classification | all | extended | 0.20 | 0.7732 / 0.8711 |
| classification | screened | current | 0.00 | 0.7838 / 0.8611 |
| classification | screened | extended | 0.00 | 0.7675 / 0.8643 |

## Completed-round diagnostic controls

These retrospective controls predict the assigned completed round on the post-round 1–3 subset. Interview score references are intentional here; these results do not demonstrate future-round prediction. Both field-relative and raw-stroke targets are rerun under both screening modes, using the same frozen cohort/splits.

| Target | Model | All MAE / RMSE | Screened MAE / RMSE |
|---|---|---:|---:|
| current_relative | mean | 1.9749 / 2.4677 | 1.8323 / 2.2923 |
| current_relative | median | 1.9339 / 2.4382 | 1.7968 / 2.2503 |
| current_relative | round_only | 1.9307 / 2.4104 | 1.7790 / 2.2286 |
| current_relative | tfidf_answers | 1.6527 / 2.0982 | 1.5052 / 1.8967 |
| current_relative | tfidf_qa | 1.5669 / 2.0204 | 1.4491 / 1.8290 |
| current_relative | bert_answers | 1.8081 / 2.3277 | 1.6529 / 2.1241 |
| current_relative | bert_answers_scaled | 1.8147 / 2.3337 | 1.6609 / 2.1354 |
| current_strokes | mean | 2.3539 / 2.9350 | 2.2214 / 2.7046 |
| current_strokes | median | 2.3556 / 2.9389 | 2.2279 / 2.7158 |
| current_strokes | round_only | 2.3537 / 2.9351 | 2.2215 / 2.7046 |
| current_strokes | tfidf_answers | 1.8032 / 2.2993 | 1.6921 / 2.1067 |
| current_strokes | tfidf_qa | 1.6866 / 2.1613 | 1.6164 / 2.0151 |
| current_strokes | bert_answers | 2.0488 / 2.6008 | 1.9544 / 2.4309 |
| current_strokes | bert_answers_scaled | 2.0599 / 2.6054 | 1.9435 / 2.4319 |
| current_relative | Shuffled training Q&A TF-IDF | 1.9728 / 2.4660 | 1.8166 / 2.2697 |

The negative control permutes training interview text using seed 42 while keeping labels and validation text fixed. It uses the same Ridge search and training-only TF-IDF fitting. Text and embeddings, if supplied, share the same training permutation.

## Interpretation and limits

- **All regression:** adding history reduces numerical-baseline MAE from 2.1471 to 2.0837 (0.0634 strokes).
  The lowest validation MAE among the combined linear text/history variants is 2.0842 (combined_tfidf_qa); this is a validation-selected comparison.
- **Screened regression:** adding history reduces numerical-baseline MAE from 2.1231 to 2.0764 (0.0466 strokes).
  The lowest validation MAE among the combined linear text/history variants is 2.0767 (combined_tfidf_answers); this is a validation-selected comparison.

Differences from the 2015–2020 reports combine a changed cohort and added source coverage; they cannot be attributed solely to history or additional years. Comparisons between all and screened also change the evaluated population. Hyperparameters, classification thresholds, neural checkpoints and blend weights are selected on the same validation sets reported here. No independent-test claims, significance tests or confidence intervals are made.

Known inherited interview-round assignment errors remain. Provider-verified history dates establish agreement between cached schedules and final-event records; they are not independent per-player finish timestamps. Multi-course, unsupported-format and unresolved events remain excluded. The source is not full career or all-tour history.

## Reproduction and verification

- Configurations: [`models/configs/archive/2015_2025/`](../models/configs/archive/2015_2025/).
- Source policy: [`history_events_2013_2025.csv`](../data/decisions/history_events_2013_2025.csv).
- Saved event assignments: [`prediction_event_splits_2015_2025.csv`](../data/decisions/prediction_event_splits_2015_2025.csv).
- Preparation: [modeling guide](../models/README.md#prepare-data). Full run loops: [historical reproduction](../models/HISTORICAL.md#expanded-20152025-matrix).
- Dataset: `outputs/datasets/2015_2025_history_v1`; source: `outputs/history/2013_2025_v1`.
- Frozen answer/Q&A caches: `outputs/embeddings/2015_2025_history_v1`.
- Runs: `outputs/runs/2025/`; execution/audit records: `outputs/2025_execution/`.

Completed **38 runs**: 8 broad linear, 16 three-seed neural, 6 retrospective/negative controls and 8 independent blends. Run metrics were recomputed from saved predictions and matched to metadata (restoring saved linear estimator float32 precision where needed because CSV does not store dtypes); prediction identities/labels were checked against the appropriate train/validation subset. Paired cohorts and language-only invariance were checked. All history provenance obeys strict cutoffs and excludes held-out source events. All 282 frozen earlier artifact hashes remain unchanged.

Implementation/configuration hashes were frozen before training and rechecked after completion in `outputs/2025_execution/code_sha256.json`. These include the working-tree changes; the source corpus manifest's Git revision alone does not identify uncommitted code.

| Artifact | SHA-256 |
|---|---|
| `outputs/datasets/2015_2025_history_v1/manifest.json` | `65f2a550cdb01ebb2711e77b476910c0ad107a2f3d6024a7d14e4b97e82db275` |
| `outputs/datasets/2015_2025_history_v1/prediction_dataset.parquet` | `f0e9a88973c60d3f4f871fc97b839aa250453112cd9e940eae7f41ea50336f41` |
| `outputs/datasets/2015_2025_history_v1/event_splits.csv` | `29438412adb4277de9aef6684d0d4c7fe2133978b77d8de66d8299996bb0466c` |
| `outputs/history/2013_2025_v1/manifest.json` | `895b3503cb84875db93179ecb59b8f8612a8f997877308168903b08f8260c00e` |
| `data/decisions/history_events_2013_2025.csv` | `ee12a0dffc3328dabdf65fcf213eab26e264ac6d9f4de4a72a745fc581da9423` |
| `outputs/embeddings/2015_2025_history_v1/answers.npz` | `3c0cf52188ba4a37a4f08882169103bf20c48005db4e2c08e51c2207037a7758` |
| `outputs/embeddings/2015_2025_history_v1/qa.npz` | `132e378104653780f36a94d4f160277e75cb8f502bd13b1b01eabf2ac058ff70` |
| `outputs/2025_execution/code_sha256.json` | `449673fcde87934ce0f9cf298b6f1a0b76d90163f81300d18845da492f3b1bd9` |

Large datasets, caches, predictions and model weights are local ignored artifacts. Versioned configs, policies, tests and this measured report provide the shareable record.
