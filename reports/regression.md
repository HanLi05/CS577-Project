# Expanded 2015–2020 comparison

For the expanded 2015–2025 cohort and 2013–2025 scoring-history reruns, see [history_2025.md](history_2025.md). The results below preserve the earlier experiment.

6798 examples; 177 events. Random event-grouped 80/10/10, seed 42. New version; old 2015–2016 split and outputs unchanged.

split       stage
test        post      450
            pre        91
train       post     4706
            pre       962
validation  post      495
            pre        94

| Test group | Model | MAE | RMSE | N |
|---|---|---:|---:|---:|
| all | mean | 2.3902 | 3.0530 | 541 |
| all | field_average | 2.4392 | 3.0598 | 541 |
| all | statistics | 2.3829 | 3.0589 | 541 |
| all | language_unscaled | 2.3902 | 3.0530 | 541 |
| all | combined_unscaled | 2.3804 | 3.0552 | 541 |
| all | language_scaled | 2.3789 | 3.0427 | 541 |
| all | combined_scaled | 2.3773 | 3.0418 | 541 |
| pre | mean | 2.8984 | 3.7755 | 91 |
| pre | field_average | 2.9796 | 3.7813 | 91 |
| pre | statistics | 2.8723 | 3.8147 | 91 |
| pre | language_unscaled | 2.8984 | 3.7755 | 91 |
| pre | combined_unscaled | 2.8690 | 3.8069 | 91 |
| pre | language_scaled | 2.8669 | 3.7467 | 91 |
| pre | combined_scaled | 2.8637 | 3.7479 | 91 |
| post | mean | 2.2874 | 2.8850 | 450 |
| post | field_average | 2.3299 | 2.8921 | 450 |
| post | statistics | 2.2839 | 2.8820 | 450 |
| post | language_unscaled | 2.2874 | 2.8850 | 450 |
| post | combined_unscaled | 2.2816 | 2.8794 | 450 |
| post | language_scaled | 2.2802 | 2.8795 | 450 |
| post | combined_scaled | 2.2789 | 2.8780 | 450 |

Validation-selected language configuration: language_unscaled; combined: combined_unscaled.

Frozen answers-only MiniLM, equal response mean, no fine-tuning. Unscaled variants reproduce the first architecture; scaled variants fit embedding-coordinate scaling on training rows only. Alpha grid extends to 100,000 to check the earlier upper-bound optimum. No test-driven hyperparameter selection.

Limits: schedule-assumed timing, possible disruptions, selected interview population, no player-history controls. More data and scaling do not guarantee useful next-round signal. Generic semantic embeddings and averaging may discard sparse predictive statements. Full-year field-relative means are zero by construction. This is an exploratory experiment, not a final significance claim.

## Interpretation

The validation-selected combined model improves test MAE by 0.002434 strokes over statistics alone. The event-bootstrap 95% interval is [-0.000821, 0.005854]; it includes zero, so this run does not establish a reliable gain. The scaled combined version has slightly better test metrics, but validation did not select it; it remains a diagnostic result, not the chosen model. The tiny 80-example training fit has MAE 0.00000812, confirming that the linear head can fit the provided representations. Unscaled language-only selected alpha=100000 and has nearly constant predictions, consistent with validation favoring shrinkage rather than a useful generalizing text fit.

Likely bottlenecks are frozen generic semantic embeddings, averaging that dilutes sparse statements, limited independent event coverage, and residual timing/selection issues. Ridge is solved directly rather than trained for epochs, so longer training is not applicable. This experiment does not establish that interview language contains no predictive information. Prioritize a timing audit and the documented Q&A/forward-looking comparisons before assuming a larger neural model is the fix. The old and expanded test sets differ, so their absolute MAEs do not isolate the benefit of more data.
