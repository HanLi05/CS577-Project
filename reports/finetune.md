# Frozen versus fine-tuned MiniLM (proposal experiment 5)

Completed 2026-12-05 on the [rebuilt 2015–2025 artifacts](rebuild_2026_12_05.md)
(all events, current+history statistics, answers representation). All results are
validation-only. No test predictions, labels or metrics were produced.

## Design

Both conditions use exactly the same pipeline, defined in the
[spec](../docs/superpowers/specs/2026-12-05-finetune-design.md):

- **Encoder:** all-MiniLM-L6-v2 at the pinned revision. Token mean pooling over the
  attention mask, then L2 normalization; this reproduces `SentenceTransformer`
  output exactly.
- **Inputs:** the first 16 usable answers per interview, each truncated to 128 tokens.
- **Head:** `InterviewModel(attention=False)`, the mean-pooling MLP head of the
  attention study (width 64, dropout 0.1), concatenated with training-fitted
  current+history statistics.
- **Training:** AdamW, head learning rate 3e-4, encoder 2e-5, weight decay 1e-3,
  batch 16 interviews, 10% linear warmup, clipping 1.0, bf16 autocast. Early
  stopping on validation (patience 2, maximum 8 epochs). Seeds 42, 43 and 44.
- **Conditions:** `frozen` trains only the head. `finetune_top2` additionally
  updates the top 2 of 6 transformer layers (3,548,928 encoder parameters).
  Dropout is active only in trainable layers.

Settings were fixed before the runs. No hyperparameters were searched.

| Task | Interviews (train+val) | Usable segments | Kept (≤16 per interview) | Interviews capped | Kept segments truncated at 128 tokens |
|---|---:|---:|---:|---:|---:|
| Regression | 10,815 | 103,293 | 94,479 (91.5%) | 1,458 | 29,213 |
| Classification | 8,841 | 71,125 | 68,263 (96.0%) | 579 | 15,897 |

## Results

Validation, seed mean ± population SD (three seeds).

### Regression (MAE / RMSE, lower is better)

| Condition | MAE | RMSE | Best epochs |
|---|---:|---:|---|
| Frozen | **2.0895 ± 0.0023** | **2.6475 ± 0.0039** | 5, 3, 3 |
| Fine-tuned top 2 layers | 2.0938 ± 0.0027 | 2.6531 ± 0.0060 | 3, 3, 2 |

### Classification (post-round improvement; 162 of 824 validation interviews improved)

| Condition | Macro-F1 | ROC-AUC | Accuracy | Balanced accuracy | Best epochs |
|---|---:|---:|---:|---:|---|
| Frozen | **0.7553 ± 0.0055** | **0.8554 ± 0.0039** | 0.8523 ± 0.0025 | 0.7449 ± 0.0136 | 4, 2, 4 |
| Fine-tuned top 2 layers | 0.7490 ± 0.0029 | 0.8486 ± 0.0059 | 0.8390 ± 0.0006 | 0.7529 ± 0.0053 | 5, 3, 4 |

Each fine-tuned run took 147–201 s on an RTX 3070, against 86–180 s frozen. The
full 12-run matrix took about 33 minutes. Per-seed metrics, histories and
timing are in each run's `metadata.json` and `training_history.json`.

### Context (not a matched comparison)

| Model (same cohort and validation set) | Regression MAE | Classification macro-F1 / ROC-AUC |
|---|---:|---:|
| Linear statistics Ridge/logistic ([rebuild](rebuild_2026_12_05.md)) | 2.0837 | 0.7715 / 0.8748 |
| Cached-vector mean pooling, answers ([history_2025](history_2025.md#frozen-segment-mean-pooling-versus-attention)) | 2.0945 ± 0.0027 | 0.7450 ± 0.0017 |

The cached-vector runs use full chunked answers and 30-epoch/patience-5 training,
so they are not the matched control. The `frozen` condition above is.

## Interpretation

- **Fine-tuning did not help.** Regression MAE is 0.004 worse and classification
  macro-F1 0.006 worse than the matched frozen encoder. Both differences are about
  1–2 seed SDs, so at best fine-tuning is no better. Only balanced accuracy is
  marginally higher, from a different threshold trade-off with lower accuracy.
- **It overfits faster.** With fine-tuning, training loss falls further per epoch
  (seed 42 regression: 0.842 vs. 0.880 at epoch 5), while validation error turns
  upward one or two epochs earlier. About 9.8k training interviews are not enough
  for task-specific adaptation of even two layers to beat the general-purpose
  sentence embedding.
- **Neither neural condition reaches the linear statistics baseline**, which is
  consistent with [experiment 7](player_shuffle.md): the language signal is
  largely redundant with current-round and historical scoring.

## Limits

- One fine-tuning depth (2 layers), one learning-rate pair and no search. A
  different schedule could change the gap; the deadline did not allow tuning.
- Truncation to 16 segments × 128 tokens drops about 9% of regression segments and
  shortens about 31% of the kept ones.
- Validation is reused for early stopping and thresholds. Three seeds give a
  spread, not an event-level confidence interval.
- GPU bf16 training is not bit-reproducible. Determinism is tested on CPU only.
- Inherited timing errors and the unscreened (`all`) event set apply as in
  [history_2025.md](history_2025.md).

## Reproduction

```bash
uv run --extra models python -m models.train --config models/configs/finetune_regression.json
uv run --extra models python -m models.train --config models/configs/finetune_classification.json
```

Outputs: `outputs/runs/2015_2025/finetune_{regression,classification}_answers_current_history_all/`.
