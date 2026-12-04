# Current-round text positive control

For the expanded 2015–2025 cohort and 2013–2025 scoring-history reruns, see [history_2025.md](history_2025.md). The results below preserve the earlier experiment.

Predict the currently assigned completed round, not the future round; diagnostic positive control only.
Post-round 1–3 subset of the existing prediction cohort; same event split. Known timing errors are deliberately not silently corrected.

5651 examples; 177 events. Split row counts: {'test': 450, 'train': 4706, 'validation': 495}.

| Target | Model | Test MAE | Test RMSE | N |
|---|---|---:|---:|---:|
| current_relative | train_mean | 1.9277 | 2.4984 | 450 |
| current_relative | train_median | 1.9049 | 2.4882 | 450 |
| current_relative | round_only | 1.8691 | 2.4533 | 450 |
| current_relative | bert_answers | 1.7643 | 2.3519 | 450 |
| current_relative | bert_answers_scaled | 1.7759 | 2.3635 | 450 |
| current_relative | tfidf_answers | 1.5872 | 2.1269 | 450 |
| current_relative | tfidf_qa | 1.5293 | 2.0783 | 450 |
| current_strokes | train_mean | 2.2189 | 2.9904 | 450 |
| current_strokes | train_median | 2.2156 | 2.9885 | 450 |
| current_strokes | round_only | 2.2167 | 2.9804 | 450 |
| current_strokes | bert_answers | 2.1194 | 2.8681 | 450 |
| current_strokes | bert_answers_scaled | 2.1290 | 2.8573 | 450 |
| current_strokes | tfidf_answers | 1.8796 | 2.5337 | 450 |
| current_strokes | tfidf_qa | 1.8124 | 2.4875 | 450 |

Shuffled-training-text TF-IDF Q&A negative control: test MAE 1.9277; alpha 100000.0.

Ridge alpha is selected independently by validation MAE for every feature/target configuration. TF-IDF vocabulary/IDF and numeric scaling fit training data only. All test metrics reported, without choosing a test winner. Frozen BERT embeddings reused exactly; no additional encoder training or downloads.

Current-round information stated in interviews is intentional for this diagnostic and would be leakage if used to claim prospective performance. Success means text/representations contain recoverable current information; it does not establish next-round value. Failure could reflect wrong assigned rounds, weak representation, or noisy outcomes. Q&A versus answers also changes context; results do not isolate encoding architecture alone. The post-round cohort is conditioned on having a valid next-round target because it preserves the existing cohort.

Checked 13115 pre-existing model source/data/result files; none changed.

## Interpretation

The positive control succeeds on both validation and test. TF-IDF Q&A reduces test current-round field-relative MAE by about 20.7% relative to the training-mean baseline, and by about 18.2% relative to the round-only baseline. Shuffled training text returns to mean-baseline performance. Frozen answer BERT also improves, but less than the lexical models. This rules against a wholly broken or random text-to-score pipeline, while leaving identified timing errors unresolved. Q&A gives the model access to interviewer score summaries that answer-only BERT lacks; answer-only TF-IDF also beats answer-only BERT, so context is not the sole difference. The first next-round tests should not be read as evidence that language carries no information; they show that these methods have not extracted reliable future-round signal. Audit and clean timing before further architecture tuning; lexical Q&A is now a useful representation to test prospectively, with existing test-reuse limitations acknowledged.
