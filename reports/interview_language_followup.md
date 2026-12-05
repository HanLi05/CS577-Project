# Interview language follow-up

All results below use validation data and the saved tournament-year splits. Hyperparameters and classification thresholds were selected on validation. These figures describe development experiments.

This report preserves the separate joint-target pilot and language analysis from
`feature/golf-models`. The later [three-seed per-task fine-tuning study](finetune.md)
uses a different architecture and input budget. Their results should be compared
within each study, not treated as repetitions of the same configuration.

## Forward-looking text and the player-specific control

On the 2015–2025 snapshot, TF-IDF models used current scoring statistics and player history, with or without Q&A text. The forward-looking lexicon and within-event/round shuffler came from the existing team branches. TF-IDF-only variants of the team recipes were run with identical examples within each comparison.

| Added text | Full MAE | Screened MAE | Full macro-F1 | Screened macro-F1 |
|---|---:|---:|---:|---:|
| None | 2.0837 | 2.0764 | .7715 | .7675 |
| Full Q&A | 2.0842 | 2.0767 | .7743 | .7648 |
| Forward-looking Q&A | 2.0831 | 2.0768 | .7757 | .7648 |
| Non-forward Q&A | 2.0844 | 2.0757 | .7701 | .7648 |
| Length-matched random Q&A | 2.0827 | 2.0767 | .7743 | .7682 |

The full-cohort forward-text macro-F1 change was +.0042 relative to stats plus history (paired tournament-bootstrap 95% interval [−.0116, +.0193]). Three full-cohort classification runs swapped interviews among golfers within the same tournament round and split. With forward-looking text, the shuffled macro-F1 scores were .7729, .7701, and .7761, versus .7757 with the original pairs. The numeric predictions were exactly invariant to the swaps. The blind manual lexicon audit is pending.

Category removal refits gave mixed results. Removing upcoming-rounds segments lowered full-cohort macro-F1 from .7743 to .7715 and left screened macro-F1 at .7648. Removing strategy segments raised screened macro-F1 to .7746, versus .7675 for stats plus history, while AUC declined from .8643 to .8629 relative to that numeric baseline.

## Supervised MiniLM fine-tuning

`python -m models.finetune_joint` accepts an enriched snapshot directory via `--data`, a local all-MiniLM-L6-v2 model snapshot via `--encoder`, a fresh `--output`, and `--tournament-filter all|screened`. The original `python -m models.finetune` invocation remains a compatibility alias. The experiment used encoder revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, seed 42, two CPU epochs, and the first 64 tokens of the concatenated answer text, including special tokens. Both neural arms used the same head initialization and batch orders, optimizing next-round regression and post-round improvement classification jointly. The fine-tuned arm updated the last transformer layer.

| Cohort | Model | MAE | RMSE | Macro-F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|
| Full | Stats + history | 2.0837 | 2.6409 | .7707 | .8751 |
| Full | Frozen MiniLM | 2.0912 | 2.6480 | .7378 | .8430 |
| Full | Fine-tuned MiniLM | 2.0928 | 2.6499 | .7447 | .8463 |
| Screened | Stats + history | 2.0764 | 2.6054 | .7679 | .8645 |
| Screened | Frozen MiniLM | 2.0892 | 2.6123 | .7101 | .8255 |
| Screened | Fine-tuned MiniLM | 2.0860 | 2.6093 | .7142 | .8293 |

Fine-tuning improved full-cohort classification AUC by .0033 over matched frozen MiniLM (paired tournament-bootstrap 95% interval [.0009, .0057]). The text models trailed stats plus history in both tasks and cohorts. This single-seed experiment used a token cap and partial encoder fine-tuning.

## Attention and qualitative examples

We replayed 12 existing Q&A attention checkpoints on the 2015–2020 validation snapshot and matched their saved predictions. We extracted the learned pooling weights and masked one segment at a time, keeping the remaining positions and numeric inputs fixed. Across runs, the median top weight was 14–19%, or 1.12–1.35 times the corresponding uniform weight. The three seeds agreed on the top segment in 3.5–7.2% of multi-segment interviews across the four task/cohort combinations. The top-weight segment caused the largest prediction shift in 13–38% of interviews across runs.

In seed 42 on the full cohort, masking a top-weight exchange about drier greens at the 2017 PGA Championship (`asap:132844`) raised predicted improvement from 12.4% to 38.8%; the golfer did not improve. At the 2020 American Express (`asap:156706`), masking a top-weight exchange about the next round brought the regression forecast from −0.54 to −1.11 strokes relative to the field, closer to the actual −1.41. A closing exchange at the 2016 U.S. Open (`asap:120521`) had 40.2% weight and moved the prediction by 0.74 strokes when masked. These examples illustrate model sensitivity. The pooling weights varied across seeds, and masking changes model inputs and contextual representations together.
