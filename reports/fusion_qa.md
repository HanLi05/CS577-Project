# Separate-model blending and Q&A attention

For the expanded 2015–2025 cohort and 2013–2025 scoring-history reruns, see [history_2025.md](history_2025.md). The results below preserve the earlier experiment.

Fixed 2015–2020 inputs and random event-grouped splits. All weights, thresholds and epochs are chosen using validation data. Neural results average all three fixed seeds.

## Binary improvement classification

| Model | Accuracy | Balanced accuracy | Macro-F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Statistics logistic | 0.8489 | 0.7489 | 0.7512 | 0.8787 |
| Independent probability blend | 0.8533 | 0.7517 | 0.7562 | 0.8823 |
| Answer attention | 0.8074 ± 0.0385 | 0.7399 ± 0.0315 | 0.7163 ± 0.0381 | 0.8342 ± 0.0259 |
| Q&A attention | 0.8304 ± 0.0156 | 0.7074 ± 0.0176 | 0.7132 ± 0.0048 | 0.8385 ± 0.0158 |

Blend text weight: 0.1; threshold: 0.35. Macro-F1 improvement: 0.005075. Event-bootstrap 95% interval: [-0.0005285464758180701, 0.017529873030648655]. ROC-AUC difference interval: [5.193861399724332e-05, 0.007029377122232214].

## Next-round regression

| Model | Test MAE | Test RMSE |
|---|---:|---:|
| Statistics Ridge | 2.3829 | 3.0589 |
| Independent prediction blend | 2.3829 | 3.0589 |
| Answers mean_pool | 2.3770 ± 0.0071 | 3.0402 ± 0.0079 |
| Answers attention | 2.3784 ± 0.0091 | 3.0388 ± 0.0039 |
| Q&A mean_pool | 2.3939 ± 0.0107 | 3.0686 ± 0.0268 |
| Q&A attention | 2.3839 ± 0.0074 | 3.0436 ± 0.0090 |

Regression blend text weight selected on validation: 0.0.

Both neural variants concatenate the same scoring features. Q&A encoding changes the textual input; BERT remains frozen, and attention architecture/hyperparameters are unchanged. Binary answer and Q&A models are newly trained matched controls. The existing answer regression results are read directly from the prior experiment.

Small differences on this previously inspected split are exploratory; no test-driven tuning or best-seed reporting. Known alignment errors remain. Bootstrap intervals condition on fixed models; seed standard deviations do not establish population significance.

Verified 13133 prior model/source/data/result files unchanged.

## Interpretation

Independent blending gives a small binary gain with validation-selected 10% text weight: two more correct test classifications out of 450. The paired event-bootstrap macro-F1 difference interval includes zero, while the ROC-AUC interval is narrowly positive; with repeated use of this test split and fixed-model conditional intervals, treat this as exploratory evidence rather than a confirmed gain. Regression selects no text contribution.

Joint Q&A context does not produce a consistent attention-model gain: mean binary macro-F1 is slightly lower than answer-only, ROC-AUC slightly higher, and balanced accuracy lower; regression MAE is slightly higher. Three-seed variability and different threshold choices must be considered, and no best test seed was selected. This experiment does not support a large hidden benefit recoverable merely by independent fusion or adding question context. It does not rule out benefits from forward-looking content selection, task-specific encoder adaptation, stronger player-history controls, or corrected labels.
