# Tournament screening: all versus screened

For the expanded 2015–2025 cohort and 2013–2025 scoring-history reruns, see [history_2025.md](history_2025.md). The results below preserve the earlier experiment.

Completed 2026-12-02 on `feature/player-history`. The 16 runs use implementation revision `081aa3bb679b4fa553e973e29dfbf4e280214a0f` and the unchanged `2015_2020_history_v2` snapshot. The preceding historical-statistics comparison remains preserved in [player_history.md](player_history.md). A separate follow-up applies the same screen to the expanded TF-IDF, MiniLM, and attention methods; see [the screened language/attention comparison](player_history.md#expanded-language-methods-with-tournament-screening).

The supplied scheduling screen retains **126 of 177 modeling events (71.19%) and 4,958 of 6,795 examples (72.97%)**. On the screened validation cohort, current-plus-history Ridge has MAE **2.1668**, compared with **2.2093** for current statistics. Full-interview text does not improve either numerical baseline on overall validation MAE, classification macro-F1, or ROC-AUC. Current statistics have the highest screened macro-F1 (0.8007); adding history improves AUC slightly (0.8687 to 0.8716) but lowers macro-F1 (to 0.7765).

These are heuristic-screened, validation-selected development results. Differences between the all and screened columns include a change in the evaluated population; they do not demonstrate that exclusions caused better prediction or corrected the remaining interview labels.

## Input and methodology

The user supplied [pga_tournament_exclusions.csv](../data/decisions/pga_tournament_exclusions.csv) with 325 tournament-year entries covering the project inventory from 2015–2025. It contains exactly **95 yes / 230 no** flags (29.23% / 70.77%), no duplicate keys or IDs, and all event keys, ESPN IDs, years, and names match the existing inventory. It was copied byte-for-byte. These are inventory entries, not all PGA TOUR events held during those years.

[The supplied methodology](../data/decisions/pga_tournament_exclusions_methodology.md) is preserved alongside the CSV. Its AI-assisted research screened overnight suspensions, postponed rounds, multiple rounds on one calendar day, extended finishes, cancellations, and date discrepancies. Same-day weather delays that did not alter date-to-round mapping were not exclusion conditions. Per-event supporting sources could not all be recovered, and the five-column CSV does not contain per-event reasons or citations. No additional evidence has been invented or independent historical re-audit claimed.

A yes flag denotes a reported scheduling/date-mapping exception, not a verified mismatch for every interview at that event. A no flag means no confirmed exception was identified, not independently established clean timing. The supplied flags are applied as-is; no events were selected for removal using model performance.

## Toggle and selection boundaries

`tournament_filter="all"` is the backward-compatible default and keeps every already-eligible snapshot event. `tournament_filter="screened"` removes all prediction examples from events marked yes in `tournament_exclusions`. Both the mode and the CSV path have CLI overrides. All does not reinstate previously excluded formats, create absent examples, or expand the prediction years.

Selection happens before task restrictions, training, validation tuning, prediction, and exported labels, using an aligned full-snapshot mask for numeric rows, text, and embeddings. Policy coverage and event-key/ID/year identity must match; malformed or unresolved flags fail rather than being treated as no. Future policy rows do not add model examples.

The immutable source snapshot, retained targets/current statistics, all historical predictors, saved split assignments, and frozen answer embeddings are unchanged. Historical scores from a flagged interview event may still contribute when already allowed by the prior history policy: the screen concerns transcript-to-round alignment, not the validity of completed scoring records. The original validation/test event exclusions in the historical reference pool remain fixed, so removing interviews never makes held-out scores available to later training examples.

Every CLI run records the mode, source policy SHA-256, an exact CSV copy, and a per-event selection audit with original split and pre/post counts. Input/audit changes detected during fitting prevent prediction and metric publication. Human validation files and the main checkout's uncommitted decision edits are untouched.

## Actual modeling retention

Only the existing 2015–2020 cohort is modeled. Of the 95 flagged inventory events, 51 occur in this snapshot; other inventory rows never become new examples. Counts in this section include preserved test membership but no test outcomes.

| Year | Events before | Events retained | Examples before | Examples retained |
|---|---|---|---|---|
| 2015 | 42 | 29 | 1578 | 1090 |
| 2016 | 35 | 20 | 1258 | 772 |
| 2017 | 30 | 23 | 1115 | 905 |
| 2018 | 26 | 19 | 1047 | 807 |
| 2019 | 26 | 21 | 1009 | 851 |
| 2020 | 18 | 14 | 788 | 533 |

| Split | Events before → retained | Pre examples before → retained | Post examples before → retained | Total before → retained |
|---|---|---|---|---|
| train | 141 → 103 | 962 → 715 | 4704 → 3520 | 5666 → 4235 |
| validation | 18 → 11 | 94 → 46 | 495 → 280 | 589 → 326 |
| test | 18 → 12 | 91 → 65 | 449 → 332 | 540 → 397 |

The screened regression fit uses 4,235 training examples and evaluates 326 validation examples across 11 events. Classification uses 3,520 post-round training examples and 280 post-round validation examples. The filtered validation set is considerably smaller than the original 589 interviews across 18 events, especially for pre-tournament interviews (46 versus 94). No test predictions, test labels, test metrics, or later-year model outcomes were produced.

## Matched feature comparisons within each mode

All 16 runs use the same current/history feature definitions, last-8/last-50 windows, frozen scaled answer embeddings, and original hyperparameter grids. Ridge alpha is selected by validation MAE; logistic C and threshold are selected by the existing validation macro-F1/AUC rule. Imputation/scaling and model parameters use only the selected training rows. No representation search, new windows, or train-plus-validation refit was performed.

Regression validation metrics (strokes; lower is better). All uses n=589; screened uses n=326. Compare feature rows within a mode to assess history/text contributions.

| Features | All MAE | All RMSE | Screened MAE | Screened RMSE |
|---|---|---|---|---|
| Current statistics | 2.2373 | 2.7952 | 2.2093 | 2.7511 |
| Current + history | 2.1701 | 2.7252 | 2.1668 | 2.7080 |
| Current + text | 2.2466 | 2.7991 | 2.2242 | 2.7571 |
| Current + history + text | 2.2133 | 2.7671 | 2.2108 | 2.7470 |

Within the screened cohort, history reduces overall MAE by **0.0425 strokes (1.92%)**. Adding text increases MAE by 0.0148 over current statistics and by 0.0439 over current-plus-history. The historical-statistics advantage is concentrated in post-round examples; pre-tournament MAE is slightly worse with history in this smaller validation subset.

| Features | Screened pre MAE | Pre RMSE | Screened post MAE | Post RMSE |
|---|---|---|---|---|
| Current statistics | 2.4919 | 3.0090 | 2.1629 | 2.7064 |
| Current + history | 2.5176 | 3.0339 | 2.1092 | 2.6506 |
| Current + text | 2.5376 | 3.0188 | 2.1727 | 2.7117 |
| Current + history + text | 2.5462 | 3.0559 | 2.1557 | 2.6929 |

Classification validation results (higher macro-F1/AUC is better). All uses n=495; screened uses n=280.

| Features | All macro-F1 | All ROC-AUC | Screened macro-F1 | Screened ROC-AUC |
|---|---|---|---|---|
| Current statistics | 0.7980 | 0.8876 | 0.8007 | 0.8687 |
| Current + history | 0.7832 | 0.8859 | 0.7765 | 0.8716 |
| Current + text | 0.7453 | 0.8445 | 0.7135 | 0.8128 |
| Current + history + text | 0.7461 | 0.8526 | 0.7343 | 0.8289 |

Screened validation contains **54 improved / 226 not improved (19.29% improved)**, versus 103 / 392 (20.81%) in all mode. Screened training contains 813 improved of 3,520 (23.10%), versus 1,072 of 4,704 (22.79%) in all mode. The classification definition remains next-round field-relative score below current-round field-relative score, with ties not improved.

| Features | Screened accuracy | Log loss | Brier |
|---|---|---|---|
| Current statistics | 0.8821 | 0.3555 | 0.1085 |
| Current + history | 0.8679 | 0.3308 | 0.1020 |
| Current + text | 0.8179 | 0.4192 | 0.1303 |
| Current + history + text | 0.8179 | 0.4125 | 0.1292 |

History reduces screened macro-F1 by 0.0242, while improving AUC by 0.0029 and lowering log loss/Brier score. The full-interview text models remain weaker than their corresponding numeric baselines on macro-F1 and AUC. This is mixed evidence for history in classification and no added overall validation benefit from this frozen text representation.

## Comparing fits on the same retained validation examples

To avoid conflating population changes with refitting, the saved all-mode models were also evaluated on exactly the screened validation IDs. Those predictions and thresholds remain fixed; they were not reselected for this subset. The screened models were fit and tuned after exclusions. Both columns below evaluate identical rows, but their fitting/tuning populations differ.

| Features | All fit, retained rows MAE | Screened refit, same rows MAE |
|---|---|---|
| Current statistics | 2.2116 | 2.2093 |
| Current + history | 2.1712 | 2.1668 |
| Current + text | 2.2204 | 2.2242 |
| Current + history + text | 2.1921 | 2.2108 |

| Features | All fit macro-F1 | Screened refit macro-F1 | All fit AUC | Screened refit AUC |
|---|---|---|---|---|
| Current statistics | 0.7975 | 0.8007 | 0.8689 | 0.8687 |
| Current + history | 0.7611 | 0.7765 | 0.8693 | 0.8716 |
| Current + text | 0.7243 | 0.7135 | 0.8343 | 0.8128 |
| Current + history + text | 0.7380 | 0.7343 | 0.8503 | 0.8289 |

On these common rows, refitting current-plus-history Ridge changes MAE from **2.1712 to 2.1668**, a small 0.0044-stroke difference. Refitting current-statistics classification changes macro-F1 from 0.7975 to 0.8007 and AUC from 0.8689 to 0.8687. Text-model refits generally worsen on the common rows. This comparison does not establish a causal improvement in label accuracy: the screen is heuristic and validation still selects model settings.

## Selected settings and reproduction

| Features | All Ridge alpha | Screened Ridge alpha | All logistic C / threshold | Screened logistic C / threshold |
|---|---|---|---|---|
| Current statistics | 0.01 | 0.01 | 0.01 / 0.35 | 0.01 / 0.35 |
| Current + history | 0.01 | 1000 | 1 / 0.35 | 0.1 / 0.35 |
| Current + text | 100000 | 100000 | 0.1 / 0.40 | 1 / 0.35 |
| Current + history + text | 10000 | 10000 | 0.1 / 0.30 | 10 / 0.30 |

Source policy SHA-256: `9a54a2dd1d7912c17e5f237a159ce1632eb9332ce63ba312197740a29daf1b97`. Snapshot manifest SHA-256: `3d69a2186909e34efbc86d12d280b6650cc52eec8ded9e07ab97d97dd27c85ec`.

Inputs remain `outputs/datasets/2015_2020_history_v2` and `outputs/embeddings/2015_2020_history_v2`. Each run is saved under `outputs/runs/screening_{task}_{variant}_{mode}_v1`, with `config.json`, `metadata.json`, `predictions.csv`, fitted models, `REPORT.md`, `tournament_screening.csv`, and `tournament_exclusions.csv`. Run directories, snapshots, and caches are local ignored artifacts; code/configs, the policy/methodology, and this report are versioned.

The eight `models/configs/archive/2015_2020/screening_{task}_{variant}.json` files default to screened and `development_only=true`. Exact command matrix:

```bash
for mode in all screened; do
  for task in regression classification; do
    for variant in current extended current_text extended_text; do
      .venv/bin/python -m models.train \
        --config "models/configs/archive/2015_2020/screening_${task}_${variant}.json" \
        --tournament-filter "$mode" \
        --output "outputs/runs/screening_${task}_${variant}_${mode}_v1"
    done
  done
done
```

Choose fresh output names to repeat these commands; existing run directories are refused. To use another list, add `--tournament-exclusions PATH`. A policy must cover every event in the chosen snapshot, and an existing output config's frozen policy hash must still match when reproducing it.

## Verification and interpretation limits

The full suite passes **218 tests**. New tests exercise real CSV validation, missing/duplicate/wrong identities, mask composition, both CLI modes and tasks, independently checked embedding positions, exclusion-target/feature perturbation invariance, empty train/validation handling, policy/audit mutation during fitting, and shared neural data selection. Final independent review identified duplicate CSV column names as an ambiguity pandas would silently rename; regression tests now reject conflicting flag/ID columns before parsing. The supplied policy has unique headers, so this validation fix does not change these 16 original screening runs. The expanded neural attention screening was run separately and is reported in [player_history.md](player_history.md#expanded-language-methods-with-tournament-screening).

Artifact checks verified all eight all-mode prediction files and tuning records reproduce the previous history-v2 runs exactly; each screened four-way comparison uses identical IDs, labels, and splits; no flagged event appears in screened predictions; no run exports test outcomes; recomputed validation metrics agree with saved metadata; copied policy bytes and run hashes match; and original snapshot/cache/main-worktree hashes remain unchanged. `git diff --check` passes.

Deferred minor from review: low-level direct calls to `train_linear`/`train_attention` freeze the policy hash but do not create the policy copy or selection audit; their generic run report currently overstates that archival guarantee. Use the documented CLI for complete provenance. All 16 reported runs used the CLI and have verified copies and audits.

The screen does not fix individual labels or prove retained matches correct. Sources are incomplete, false positives/negatives remain possible, and excluding certain events changes the studied tournament/player population. Only 11 validation events remain, and validation is reused for regularization/threshold selection; no independent final holdout or confidence intervals are claimed. The filter changes the interview cohort only, with previously constructed historical scores held fixed. These limits should accompany any use of the screened results in the project write-up.
