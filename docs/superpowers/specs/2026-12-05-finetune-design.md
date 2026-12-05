# Frozen versus fine-tuned MiniLM (proposal experiment 5)

The proposal asks whether supervised fine-tuning of Sentence-BERT, with gradients
from the prediction loss, improves over frozen representations "under comparable
prediction architectures."

## Approach

A new `kind: "finetune"` recipe trains the MiniLM encoder end to end with the
existing mean-pooling interview head (`InterviewModel(attention=False)`) and the
same training-fitted statistics features. Each interview is encoded on the fly:

- The usable segments are the non-empty answers, in cache order. Only the first
  `max_segments` (16) are kept.
- Each segment is the first `max_tokens` (128) tokens of the answer (answers) or
  of the question/answer pair (qa, `longest_first` truncation).
- Segment vectors use MiniLM's own pipeline: token mean pooling over the
  attention mask, then L2 normalization. This was checked to equal
  `SentenceTransformer` output exactly.

Conditions are defined by `train_layers`, the number of top transformer layers
that receive gradients:

| Condition | `train_layers` | Trainable |
|---|---:|---|
| `frozen` | 0 | Head only. Encoder in inference mode |
| `finetune_top2` | 2 | Top 2 of 6 layers, plus the head |

Embeddings and lower layers stay frozen. The frozen condition is the matched
control. It uses the same truncation, segment cap, head, statistics, seeds, batch
order, optimizer and early stopping, and differs only in encoder gradients. It
is intentionally not compared directly with the cached-vector `mean_pool` runs,
which use full chunked answers.

## Training

- AdamW with parameter groups: encoder learning rate 2e-5, head learning rate 3e-4,
  weight decay 1e-3. Linear warmup over the first 10% of steps. Gradient
  clipping at 1.0.
- MSE on standardized targets (regression) or BCE (classification).
- Early stopping on validation MAE / macro-F1 (patience 2, maximum 8 epochs), with
  the existing threshold selection and ROC-AUC tie-break.
- bf16 autocast on CUDA, fp32 on CPU. Seeds 42/43/44.
- Checkpoints store only trainable parameters. Metadata records device, wall
  time, best epochs, trainable parameter counts and truncation statistics.
- Development-only. No test rows enter training, prediction or export.

## Out of scope (deadline)

Full fine-tuning, attention pooling with fine-tuning, hyperparameter search, and
language shuffle with fine-tuning (rejected with a clear error).

## Validation

Tests use a tiny randomly initialized BERT and a local vocabulary file (no
download). They check:
- frozen layers stay bit-identical while unfrozen layers change
- the frozen condition leaves the whole encoder unchanged
- truncation and segment caps
- an end-to-end development run without test outputs
- per-seed CPU determinism
- rejection of unsupported options
