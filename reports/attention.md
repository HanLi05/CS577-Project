# Tiny answer-attention versus mean pooling

For the expanded 2015–2025 cohort and 2013–2025 scoring-history reruns, see [history_2025.md](history_2025.md). The results below preserve the earlier experiment.

Frozen MiniLM; 6798 examples; same event splits as expanded baseline. Neural models include identical statistical inputs. Seeds: [42, 43, 44].

| Model | Trainable parameters | Test MAE | Test RMSE |
|---|---:|---:|---:|
| mean_pool | 27777 | 2.3770 ± 0.0071 | 3.0402 ± 0.0079 |
| attention | 96962 | 2.3784 ± 0.0091 | 3.0388 ± 0.0039 |
| Ridge statistics | — | 2.3829 | 3.0589 |
| Ridge combined_unscaled | — | 2.3804 | 3.0552 |

Attention MAE reduction versus matched mean-pooling MLP: -0.001359 strokes (positive favors attention). This comparison tests the added self-attention and learned pooling together; it is not an isolated pooling-only ablation.

Architecture: 384→64 projection; two 2-head self-attention layers, feedforward width 128, sinusoidal answer positions, learned masked attention pooling; 32-unit prediction head. Matched mean control uses the same projection and head with uniform pooling and no attention layers. BERT and chunk pooling remain frozen. Answers retain interview order; padding receives zero pooling weight.

AdamW, training MSE, validation-MAE early stopping (patience 5, maximum 30 epochs), three seeds. No test-driven tuning or seed selection. Existing test set was previously inspected; these are exploratory results. No player history controls or full timing audit. Seed variation is not a confidence interval over events.

Interpretation: attention and matched mean pooling are effectively tied on this run. The 0.0014-stroke MAE difference is smaller than the observed seed variation; this is not evidence of a reliable gain from attention. All attention seeds selected epoch 1 on validation, with later training reducing training error but not improving validation MAE. Training longer is not supported by those curves. Both neural models are only slightly better than the Ridge references on this test set.
