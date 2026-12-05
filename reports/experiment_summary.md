# Golf interview prediction: experiment summary

For the expanded 2015–2025 cohort and 2013–2025 scoring-history reruns, see [history_2025.md](history_2025.md). The results below preserve the earlier experiment.

These are historical exploratory results, preserved during consolidation, from
before the player-history study. The dataset and saved random event-grouped
80/10/10 splits were not changed. Results are not an independent final
evaluation: the test events have been inspected repeatedly and known timing
mistakes remain. Later development-only history and language comparisons are
documented in [player_history.md](player_history.md); see [the experiment
index](README.md) for current scope and reproduction guidance.

## Snapshot and targets

- 2015–2020: 6,798 examples from 177 events; regression test has 541 examples (450 post-round, 91 pre-tournament).
- Binary improvement uses the 5,651 post-round 1–3 examples; 85 of 450 test examples improved.
- Regression: next-round strokes minus that round's full-field mean.
- Improvement: next-round field-relative score is lower than the completed round's score. Ties are not improvement.
- Player/event/round duplicates retain the lowest interview ID. Flagged formats and missing target/history are excluded.

## Main results

| Experiment | Test result | Interpretation |
|---|---|---|
| Statistics Ridge | MAE 2.3829, RMSE 3.0589 | Reference regression baseline |
| Frozen answers + statistics Ridge | MAE 2.3804 | Negligible gain |
| Answer-attention regression, three seeds | MAE 2.3784 ± 0.0091 | No clear gain over matched mean pooling (2.3770 ± 0.0071) |
| Q&A-attention regression, three seeds | MAE 2.3839 ± 0.0074 | Question context did not improve regression |
| Majority classification | Accuracy 81.1%, balanced accuracy 50.0%, macro-F1 0.448 | High accuracy from imbalance alone |
| Statistics logistic | Accuracy 84.9%, balanced accuracy 74.9%, macro-F1 0.751, ROC-AUC 0.879 | Strong current-score baseline |
| Joint statistics + BERT logistic | Accuracy 84.7%, macro-F1 0.749 | No added gain from joint features |
| Independently trained probability blend | Accuracy 85.3%, macro-F1 0.756, ROC-AUC 0.882 | Validation chose 90% statistics / 10% text; only two additional correct test predictions |
| Answer-attention classification, three seeds | Macro-F1 0.716 ± 0.038 | More variable and weaker than statistical logistic |
| Q&A-attention classification, three seeds | Macro-F1 0.713 ± 0.005 | No consistent gain from question context |

The blend's paired event-bootstrap 95% interval for macro-F1 improvement is approximately [-0.00053, 0.01753], including zero. Its ROC-AUC difference interval is narrowly positive, approximately [0.00005, 0.00703]. These intervals condition on fitted models and validation-selected settings; they do not resolve repeated-test-use concerns. Neural ± values are population standard deviations across three fixed seeds, not confidence intervals over events.

## Current-round positive control

| Features | Current-round field-relative test MAE |
|---|---:|
| Training mean | 1.9277 |
| Round only | 1.8691 |
| Frozen answer BERT | 1.7643 |
| Answer TF-IDF | 1.5872 |
| Q&A TF-IDF | 1.5293 |
| Q&A TF-IDF with shuffled training texts | 1.9277 |

Text contains recoverable information about completed performance. This does not establish future-round information. A plausible explanation for the weak added future value is that language often repeats current performance already available numerically; the improvement label itself also favors regression toward the mean.

## Quality limitations and next work

The schedule-based matching rule has confirmed round conflicts in the 2015 Open, 2016 US Open and 2018 HSBC examples. See [data_audit.md](data_audit.md). The 89 heuristic score flags are not an error rate and must not be automatically relabeled. Transcript score mentions can be wrong too.

Remaining priorities include completing the blind timing review, conservatively
correcting or quarantining unresolved examples, testing forward-looking evidence
extraction, and reserving a final untouched evaluation. Past-only history
features were added in the later development study; that work and its limits are
reported in [player_history.md](player_history.md). Avoid tuning architectures
until a desired test score appears.

## Reproduction after consolidation

Use [models/README.md](../models/README.md). The reorganized Ridge predictions reproduce the saved regression outputs within numerical tolerance, and every thresholded binary linear prediction matches its historical counterpart. Historical detailed reports in this directory preserve original findings; old script names/relative paths in those reports describe the archived layout. New runs use shared code and explicit configs; regenerated neural curves can differ because batching/RNG handling is now centralized.
