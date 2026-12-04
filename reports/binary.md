# Next-round improvement classification

For the expanded 2015–2025 cohort and 2013–2025 scoring-history reruns, see [history_2025.md](history_2025.md). The results below preserve the earlier experiment.

1 if next-round field-relative score < current-round field-relative score minus 1e-9; otherwise 0. Ties are not improvement.
Existing 2015–2020 post-round 1–3 examples, unchanged event-grouped 80/10/10 splits; pre-tournament excluded.

Class balance: {'train': {'n': 4706, 'improved': 1072, 'not_improved': 3634, 'improved_fraction': 0.22779430514237145}, 'validation': {'n': 495, 'improved': 103, 'not_improved': 392, 'improved_fraction': 0.2080808080808081}, 'test': {'n': 450, 'improved': 85, 'not_improved': 365, 'improved_fraction': 0.18888888888888888}}.

| Model | Accuracy | Balanced accuracy | Macro-F1 | ROC-AUC | Improvement recall |
|---|---:|---:|---:|---:|---:|
| majority | 0.8111 | 0.5000 | 0.4479 | 0.5000 | 0.0000 |
| statistics | 0.8489 | 0.7489 | 0.7512 | 0.8787 | 0.5882 |
| bert_answers | 0.7067 | 0.6477 | 0.6100 | 0.6847 | 0.5529 |
| bert_answers_scaled | 0.7289 | 0.6434 | 0.6186 | 0.6824 | 0.5059 |
| tfidf_answers | 0.7644 | 0.6969 | 0.6663 | 0.7724 | 0.5882 |
| tfidf_qa | 0.7489 | 0.6782 | 0.6479 | 0.7690 | 0.5647 |
| combined_bert_answers | 0.8467 | 0.7475 | 0.7487 | 0.8783 | 0.5882 |
| combined_bert_answers_scaled | 0.8311 | 0.7289 | 0.7269 | 0.8636 | 0.5647 |
| combined_tfidf_answers | 0.8489 | 0.7489 | 0.7512 | 0.8786 | 0.5882 |
| combined_tfidf_qa | 0.8489 | 0.7489 | 0.7512 | 0.8785 | 0.5882 |

Validation-selected language model: tfidf_qa; combined: combined_bert_answers. Selected combined minus statistics test macro-F1: -0.002509; paired event-bootstrap 95% interval: [-0.008035075244988681, 0.0].

Models are logistic regression. Vocabulary/IDF, score scaling and embedding scaling fit training data only. Numeric features are current-round relative score, tournament-to-date average relative score, and one-hot round. Neither next-round score nor labels are inputs. Decisions use validation-selected thresholds rather than automatically using 0.5; all tuned thresholds and C values are saved.

The majority predictor uses the TRAINING majority class and training prevalence as its probability. Accuracy alone is misleading under imbalance. A model may gain over majority merely by learning regression toward the mean from current scores; only combined-versus-statistics measures added language value. Text-only improvement classification can benefit from descriptions of current scores without forecasting new next-round information.

Known schedule-based alignment errors remain unchanged. This is an exploratory task change on an already inspected split, not an independent final evaluation. Test scores are not directly comparable with regression MAE. The paired event bootstrap conditions on fixed fitted models and selected thresholds; seed variability is not measured for these deterministic fits.

Checked 13124 pre-existing model/source/data/result files; none changed. Confusion matrices, class-specific precision/recall, average precision, log loss and Brier scores are in comparison.json.

## Interpretation

Binary improvement is substantially more discriminable with current-event statistics than with a majority decision: test balanced accuracy rises from 0.5000 to 0.7489, macro-F1 from 0.4479 to 0.7512, and ROC-AUC from 0.5000 to 0.8787. The statistics model identifies 50 of 85 improved golfers (58.8% recall) with 33 false positives; improved-class precision is 60.2%.

The validation-selected text model is TF-IDF Q&A (test macro-F1 0.6479, ROC-AUC 0.7690), while validation selects BERT plus statistics among combined variants. That combined model identifies the same 50 improved golfers but adds one false positive, producing macro-F1 0.7487 versus statistics-only 0.7512. Its paired event-bootstrap macro-F1 difference interval includes zero. Combined TF-IDF variants have the same thresholded test predictions as statistics-only. There is no demonstrated added classification value from language in this run.

This result is consistent with text recovering aspects of current performance that are already directly supplied to the statistical model. Because the improvement label subtracts current performance, regression toward the mean gives a strong statistical signal even if the next-round outcome itself is hard to forecast. The classification success therefore does not establish strong prospective language information. Accuracy below the majority baseline does not by itself mean text has no signal: the text-only model has better balanced accuracy, macro-F1 and ROC-AUC, but chooses more minority predictions.
