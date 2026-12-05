# Attention-guided ablation and qualitative error analysis

Status: approved for implementation on a separate branch, 2026-12-05.

## Why this is the next contribution

The user wants a useful ablation experiment without duplicating teammates' work.
This extends the proposal's final paragraph: interpret attention weights alongside
language ablations and prediction errors. The question is: **does removing an
answer with high attention change the prediction more, and does that change help
or hurt prediction accuracy?**

Repository baseline: `feature/forward-looking-extraction` at `67d728d`.
The local `feature/player-history` branch was fast-forwarded from `44ed61f` to
`ef8c57f`; the new forward-looking branch was checked out tracking its remote.
Six incoming commits change 17 files (1,204 additions, 40 deletions).

| TODO | Evidence in the incoming work | Ownership boundary for this plan |
|---|---|---|
| Fine-tune Sentence-BERT | No supervised encoder fine-tuning implementation found; embeddings remain frozen | Leave for a separate experiment |
| Forward-looking analysis | `models/forward.py`, v1 lexicon, full/forward/nonforward/random subsets, five category-removal ablations, linear recipes, blind annotation tools | Reuse the tags; do not rebuild extraction or run the teammate's comparison matrix |
| Player-specific control | `event_round` shuffling in linear and neural training; synchronized text/vector reassignment, singleton audit, tests | Leave shuffle experiments to the existing implementation |
| Qualitative model analysis | `InterviewModel.forward(return_weights=True)` exists, but no saved-model interpretation/deletion workflow or qualitative report was found | Own this extension |

The incoming forward-looking plan explicitly leaves manual validation, experiment
runs, and its report unchecked. No forward-looking or event-round-shuffle run
directories or corresponding results report were found locally. That establishes
local availability, not whether a teammate has run them elsewhere. Coordinate
ownership around this boundary before someone starts the same follow-up.

Other incoming work adds automatic CUDA/CPU device selection and portable CPU
checkpoints. It does not add Apple MPS support.

## Approaches considered

1. **Attention-guided deletion with fixed checkpoints — recommended.** Reuses
   trained models, directly develops the qualitative-analysis TODO, and makes a
   distinct contribution from retraining on the teammate's text subsets.
2. **Train mean-pooling and attention models on forward-looking subsets.** A valid
   later extension (explicitly outside the teammate's current scope), but needs
   more training and duplicates much of the planned experiment-6 comparison.
3. **Fine-tune the encoder.** Still open, but introduces a separate training and
   model-selection study instead of answering the user's ablation question.

The user approved this approach and its implementation on 2026-12-05. This is a bounded offline analysis tool, not a new model pipeline.

## Fixed scope and inputs

- Primary task: next-round regression, answers-only frozen MiniLM, current plus
  history statistics, all eligible events, saved seeds 42, 43, 44.
- Source run: `outputs/runs/2025/history_attention_regression_answers_extended_all_v1`.
  Use its attention and matched mean-pooling checkpoints, fitted statistics
  transform, config, predictions and input hashes.
- Snapshot/cache: `outputs/datasets/2015_2025_history_v1` and
  `outputs/embeddings/2015_2025_history_v1`.
- Local readiness check reproduced 995 validation predictions at seed 42:
  maximum absolute difference was `2.384185791015625e-07` for attention and zero
  for mean pooling. Validation contains 30 events, 9,505 segments and three
  single-segment interviews. Full three-seed verification belongs to execution.
- Classification, Q&A, screening variants, retraining, lexicon revision, encoder
  fine-tuning and new shuffle experiments are later extensions.

## Experimental design

For each checkpoint seed, get attention-pooling weights from the original full
interview in evaluation mode. These are the final pooling weights, not the
Transformer's internal token/self-attention matrices. Rank usable answer segments
by weight, breaking ties by original segment index.

| Condition | Input to the fixed model |
|---|---|
| Full | Original interview |
| Top | Mask the one highest-weight segment |
| Bottom | Mask the one lowest-weight segment |
| Random | Mask one uniformly sampled segment, for each of 20 draws |

Use SHA-256-derived seeds from `(experiment_seed=42, interview_id, draw)` so random
choices are independent of row order and shared across checkpoint seeds. A random
choice may coincide with top/bottom; report this overlap rather than resampling
until it favors a comparison. Apply the **same segment deletions** to the matching
mean-pooling model; its uniform weights do not define an alternative ranking.

Implement deletion by marking the original segment position as padding. Do not
compact the sequence: that would change positional encodings of surviving
segments. Keep statistics, targets, order, checkpoint and normalization fixed.
Never refit the statistics transform or re-encode text.

Primary comparisons use the identical cohort of interviews with at least two
segments (992 locally). Single-segment interviews retain their baseline prediction,
are marked ineligible, and remain in coverage/full-cohort exports. Never feed an
all-masked interview to either neural model.

Random deletion controls segment count, not token count. Export removed-answer
whitespace word counts for every condition. Add one prespecified sensitivity:
sample a random segment from the same `floor(log2(max(1, word_count)))` bin as the
top segment, again with 20 draws. Include the top segment in that pool, and flag
interviews where it is the only candidate: those have no informative length
comparison. Use the same masks in both models and report that sensitivity on its
own matched, informative cohort. Do not call word counts tokenizer lengths.

## Outcomes and interpretation

For every eligible interview, seed and condition, save the prediction, signed
change, absolute prediction change, and change in absolute error relative to full.
Positive error change means deletion worsened prediction. Report MAE/RMSE on the
same eligible rows, per seed and mean/population standard deviation across seeds.
For random controls compute each draw's metric before averaging; do not average
random predictions first and inadvertently evaluate an ensemble.

Primary contrasts: top minus random in absolute prediction change and in error
change. Average repeated draws and checkpoint seeds **within each interview**,
then resample whole validation events together for 2,000 paired bootstrap draws
(seed 42). Report descriptive 95% intervals and event/row counts. Repeated seeds
are not independent data points. Do not reuse `evaluate.event_bootstrap` unchanged:
it hard-codes test rows. Intervals are conditional on fitted, validation-selected
models; they do not establish independent-test significance.

Large prediction movement suggests model sensitivity. Increased error after
deletion suggests the passage helped this fixed model; decreased error suggests
it hurt. Little movement may indicate reliance on statistics. None of these alone
establishes causal importance or the absence of predictive language information.
Masking also changes the model's input distribution.

## Qualitative review and category overlay

Freeze `forward_lexicon_v1.json` and reuse `usable_segments`/`tag_segment`; describe
matches as heuristic topic tags, not human-validated future intent. Tags can arise
from the question even though the model consumes answers only. Display questions
as context and make that distinction explicit. Categories may overlap.

Select up to 12 distinct validation cases using seed 42: three largest baseline
absolute errors; three largest positive top-deletion error changes; three most
negative top-deletion error changes; three uniformly sampled remaining eligible
interviews. Process buckets in that order, break ties by interview ID, require the
appropriate sign, and report shortfalls instead of silently changing the rule.
For these cases also remove each segment individually, keeping positions fixed,
to compare weight with observed prediction sensitivity. Show all three checkpoint
seeds, not only the most striking one.

Each case shows ID/event/stage, observed target, full and ablated predictions,
answer excerpts and question context, weights, category tags, removed word counts,
and a manually written interpretation. Include helpful, harmful and low-sensitivity
examples where the selection produces them. Mark suspected timing/label anomalies
for later audit without modifying labels. Describe category frequency and attention
mass together so common tags are not mistaken for special importance; category
ablation claims remain the teammate's separate experiment.

## Global constraints

- Validation only; no test inference, test labels in exports, tuning or retraining.
- Preserve source artifacts; write only to a fresh analysis directory.
- Verify input hashes, exact interview/segment alignment and full-prediction reproduction before ablation; use absolute tolerance 1e-5 and relative tolerance 0.
- Seeds 42, 43, 44; 20 random draws; 2,000 paired event-bootstrap draws with seed 42.
- Preserve segment positions and keep at least one usable segment per model input.
- No new dependencies; use the existing Python 3.12, NumPy, pandas, PyTorch and scikit-learn environment.

## Deliverables and acceptance

One analysis CLI with input/checkpoint verification, segment/case exports,
perturbation predictions, descriptive summaries and a run manifest; one reviewed
`reports/attention_ablation.md`, linked from the experiment index. Input/model
digests and Git revision identify exactly what was analyzed. The code has focused
tests for cohort matching, mask semantics, deterministic controls, saved-transform
reuse and event-level aggregation. A null result is a complete useful outcome.

Current branch verification: `UV_CACHE_DIR=/tmp/cs577-uv-cache uv run --offline
--locked --extra models --extra dev pytest -q` passed all 276 tests. This verifies
the pulled implementation, not the proposed experiment, which has not been run.
