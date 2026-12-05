# Attention Ablation and Error Analysis Implementation Plan

**Status: completed and reviewed, 2026-12-05.**

- [x] Saved-run loading and full-prediction verification (`df82e3f`).
- [x] Matched attention-guided and random deletions (`bc2cd1e`).
- [x] Paired summaries and qualitative case selection (`ea51f95`).
- [x] Reproducible analysis CLI (`05e7ff2`).
- [x] Frozen study executed; measured report and qualitative interpretations
  completed and linked from the model and report indexes.

See the [measured report](../../../reports/attention_ablation.md) for findings,
limitations, reproduction instructions and the source manifest. Review confirmed
995 validation interviews across 30 events, with 992 deletion-eligible interviews
and three unchanged singletons. All six checkpoints reproduced saved predictions
with maximum absolute difference `4.76837158203125e-07`; all recorded input,
output and code hashes matched, and summaries recomputed from exported predictions
matched the saved results.

Verification before integration: **304 tests passed** on the feature branch and
**315 tests passed** on a temporary merge with main at `4bcf584`, including the
report and README updates. No merge-blocking review findings remained. Subsequent
completion-record edits are documentation only; the user requested reuse of these
confirmed test results.

The steps below preserve the original implementation recipe, rather than serving
as an outstanding checklist or attesting to historical failing-test runs.

**Goal:** Test whether highly weighted interview answers influence a fixed model's predictions and use those ablations to explain prediction errors.

**Architecture:** Load saved regression checkpoints and their fitted statistics transform, reproduce full validation predictions, then mask selected segment positions without retraining. A small analysis module produces auditable predictions and segment records; a separate summarizer creates paired comparisons and qualitative worksheets. Existing training, extraction and model code are consumed unchanged.

**Tech Stack:** Existing Python 3.12, NumPy, pandas, PyTorch, scikit-learn and pytest.

**Spec:** [Attention ablation design](../specs/2026-12-05-attention-ablation-design.md). Approved for native implementation on a separate branch, 2026-12-05.

## Global Constraints

- Validation only; no test inference, test labels in exports, tuning or retraining.
- Preserve source artifacts; write only to a fresh analysis directory.
- Verify input hashes, exact interview/segment alignment and full-prediction reproduction before ablation; use absolute tolerance 1e-5 and relative tolerance 0.
- Seeds 42, 43, 44; 20 random draws; 2,000 paired event-bootstrap draws with seed 42.
- Preserve segment positions and keep at least one usable segment per model input.
- No new dependencies; use the existing Python 3.12, NumPy, pandas, PyTorch and scikit-learn environment.

## Review Focus

- Same-size but reordered/stale snapshots or caches must fail verification, not silently pair the wrong text with a target (Task 1).
- A fitted preprocessing transform must be reused; a test that raises on any `fit` call guards against accidental validation fitting (Task 1).
- Singleton interviews and interior deletions must avoid all-padding inputs and positional shifts (Task 2).
- Row reordering, weight ties and one-candidate length bins must produce stable, explicitly reported controls (Task 2).
- Repeated seeds/draws and unequal event sizes must preserve pairing without treating repeats as independent interviews (Task 3).

## Files and boundaries

| File | Responsibility |
|---|---|
| Create `models/ablation.py` | Saved-run loading, full prediction verification, deterministic masks, inference and CLI |
| Create `models/ablation_report.py` | Per-interview effects, metrics/bootstrap, case selection and report rendering |
| Create `tests/modeling/test_ablation.py` | Tiny persisted-checkpoint fixture, alignment/inference/mask tests and CLI integration |
| Create `tests/modeling/test_ablation_report.py` | Hand-computed effects, event resampling, case-selection and artifact-schema tests |
| Create `reports/attention_ablation.md` | Measured findings and reviewed qualitative cases after execution |
| Modify `models/README.md`, `reports/README.md` | Analysis invocation and measured-report link, after results exist |

Reuse `dataset.prepare_task_data`, `features.load_embeddings`,
`forward.usable_segments`, `forward.tag_segment`, `attention.InterviewModel`,
`training.collate` and `evaluate.regression_metrics`. Do not extend `train.py`,
`training.py`, `forward.py`, the lexicon, or the teammate's recipes.

### Task 1: Load and verify a fixed regression run

**Files:** `models/ablation.py`; `tests/modeling/test_ablation.py`.

**Interfaces:**

- Define `AnalysisRun` dataclass with `config: dict`, `data: pd.DataFrame`,
  `text: pd.DataFrame`, `vectors: list[np.ndarray]`, `stats: np.ndarray`,
  `models: dict[str, InterviewModel]`, `states: dict[str, dict]`,
  `saved: pd.DataFrame`, `hashes: dict[str, str]`. Data/text/vectors/stats/saved
  contain validation rows only, in exactly the same interview-ID order.
- `load_run(run: Path, seeds: tuple[int, ...] = (42, 43, 44)) -> AnalysisRun`.
- `predict(run: AnalysisRun, model_name: str, removed: list[int | None]) -> tuple[np.ndarray, list[np.ndarray]]` returns predictions in stroke units and pooling weights; `None` means retain the full interview. Task 1 supports the all-`None` path; Task 2 adds deletion.
- `verify_full(run: AnalysisRun) -> pd.DataFrame` returns columns
  `interview_id, model, expected, actual, absolute_difference`; fails on mismatch.

- **Step 1: Add failing fixture-based tests.** Use a tiny locally saved random
  `InterviewModel`, a training-fitted statistics transform and train/validation/test
  snapshot; reuse `run_fixture` from `tests/modeling/test_history_runs.py` for the
  snapshot structure. Persist six named states without a training loop. Test
  `test_load_run_validation_only`, `test_verify_full_reproduces_saved_predictions`,
  `test_load_run_rejects_reordered_ids_or_changed_hash`, and
  `test_load_run_never_refits_transform`. Assert exact validation IDs/order,
  `stats.dtype == np.float32`, six checkpoint names, and `np.allclose(actual,
  expected, atol=1e-5, rtol=0)`. Monkeypatch the loaded transform's `fit` to raise.
  Corrupt one saved prediction by 0.01 and require `ValueError`.
- **Step 2: Run** `uv run --offline --locked --extra models --extra dev pytest tests/modeling/test_ablation.py -q`; expect failure for the absent loader.
- **Step 3: Implement the interfaces.** Require `kind=attention`,
  `task=regression`, `outcome=next`, `representation=answers`,
  `statistics_feature_set=current_history`, `tournament_filter=all`,
  `development_only=true` and no language shuffle. Accept legacy configs without
  a `years` key; reconstruct membership through `prepare_task_data` rather than
  guessing positions. Validate saved config input hashes plus cache provenance,
  usable-segment counts against offsets, unique IDs, finite vectors/stats, and
  exact validation label agreement with saved predictions. Load the persisted
  transform from the trusted local `models.pkl`, and `.pt` states with CPU map
  location; verify state names/dimensions and run in `eval()`/`inference_mode()`.
  Select validation before calling `transform` or inference; never call `fit`.
  Restore each checkpoint's target scale and mean. Hash source config, metadata,
  predictions, model pickle, checkpoints, cache and snapshot inputs in `hashes`.
- **Step 4: Run the same tests; expect all passing.** Reject classification,
  shuffled, mismatched and nonfinite inputs with useful messages.
- **Step 5: Commit** the loader and tests as `feat: verify saved models for validation ablations`.

### Task 2: Construct matched deletions and run inference

**Files:** extend `models/ablation.py` and `tests/modeling/test_ablation.py`.

**Interfaces:**

- `deletion_choices(weights: np.ndarray, word_counts: np.ndarray, interview_id: str, draws: int = 20, seed: int = 42) -> pd.DataFrame` returns
  `condition, draw, removed_index, eligible, length_informative`. Conditions are
  `full`, `top`, `bottom`, `random`, `random_length`; nonrandom draw is `-1`.
- Extend Task 1's `predict` to accept one removed index per interview.
- `run_ablation(run: AnalysisRun, lexicon_path: Path, draws: int = 20, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]` returns segment and prediction tables.
- Segment schema: `interview_id, event_key, stage, seed, segment_index, question,
  answer, word_count, categories, weight`; prediction schema: `interview_id,
  event_key, stage, split, seed, model, condition, draw, removed_index,
  removed_word_count, eligible, length_informative, label, prediction`.
  Here `seed` is checkpoint seed and `model` is `attention` or `mean_pool`.

- **Step 1: Add failing tests.** `test_top_bottom_and_ties_use_original_indices`
  uses weights `[.6,.2,.2]` and expects top index 0 and bottom index 1.
  `test_random_controls_are_stable_by_id` compares choices before/after row
  reordering and across checkpoint seeds. `test_length_control_marks_degenerate_bin`
  uses word counts `[16,2,2]` with top index 0; expect all length draws to index 0
  and `length_informative == False`. `test_singleton_is_unchanged_and_ineligible`
  requires no removed index and finite baseline predictions.
  `test_interior_deletion_preserves_positions` compares inference to a direct
  model call whose original middle position has `padding=True`, with unchanged
  sequence shape. Modify only the masked vector by a large finite value and
  assert the result stays equal at `atol=1e-5, rtol=0`.
- **Step 2: Run** the Task 1 test command; expect failures for missing deletion behavior.
- **Step 3: Implement the interfaces.** Derive per-ID/per-draw randomness
  using SHA-256, never Python's salted `hash`. Use uniform choices over all
  segments for `random` and the top segment's log2 word-count bin for
  `random_length`. Use original full-attention weights for every choice. Mask
  the same selected indices in the matched mean-pooling model. Calculate tags
  using the existing lexicon and question+answer inputs; never use tags to
  select deletions. Preserve singleton records without running an all-masked
  input. Cache inference by `(model, checkpoint seed, interview_id, removed_index)`
  to reuse duplicate random draws while preserving separate draw records.
- **Step 4: Run all ablation tests; expect passing.** Assert coverage and
  labels are identical across conditions, every eligible deletion removes one
  segment, mean-pooling masks equal attention masks, and input arrays are unchanged.
- **Step 5: Commit** as `feat: compare attention-guided and random segment deletions`.

### Task 3: Summarize effects and select reproducible qualitative cases

**Files:** `models/ablation_report.py`; `tests/modeling/test_ablation_report.py`.

**Interfaces:**

- `effect_rows(predictions: pd.DataFrame) -> pd.DataFrame` adds
  `signed_change, absolute_change, error_change` by a validated full-condition join.
- `summarize(effects: pd.DataFrame, bootstrap_draws: int = 2000, seed: int = 42) -> dict` returns per-condition metrics, seed summaries, coverage,
  top/random overlap and paired event intervals for top-minus-random movement
  and harm, separately for attention and mean pooling. Include length sensitivity.
- `select_cases(effects: pd.DataFrame, per_bucket: int = 3, seed: int = 42) -> pd.DataFrame` returns unique `interview_id, bucket, rank`, plus shortage counts in `DataFrame.attrs['shortages']`.
- `write_report(output: Path, segments: pd.DataFrame, effects: pd.DataFrame, summary: dict, cases: pd.DataFrame, case_deletions: pd.DataFrame) -> None` writes `REPORT.md` and `cases.md` for human review.

- **Step 1: Add failing tests.** `test_effect_signs_are_hand_computable` uses
  label 2, full prediction 1, top prediction 0 and random prediction 1.5;
  assert top movement 1, top error change 1, random error change -0.5 and
  top-minus-random harm 1.5. `test_random_metrics_precede_averaging` uses random
  predictions on opposite sides of a target and verifies their MAEs are averaged,
  not the predictions. `test_bootstrap_preserves_event_pairs` uses unequal event
  sizes and a constant per-interview contrast; expect identical interval bounds
  at that constant. Duplicating all draw records must not change the estimate
  or interval. `test_case_selection_signs_ties_and_shortages` asserts deterministic
  IDs, disjoint buckets, correct signs and explicit shortages.
- **Step 2: Run** `uv run --offline --locked --extra models --extra dev pytest tests/modeling/test_ablation_report.py -q`; expect missing-function failures.
- **Step 3: Implement the interfaces.** Join on ID/seed/model with explicit
  cardinality checks. Apply the common eligible cohort before comparisons; use
  only informative length-bin rows for that sensitivity's paired baseline too.
  Average draw/seed effects per interview, resample whole events with replacement,
  and calculate interview-weighted means within each replicate. If fewer than two
  eligible events remain, report intervals as unavailable. Keep pre/post stage
  summaries descriptive. Select cases using attention seed 42 in the spec's
  bucket order. Render category frequency, attention mass and overlap counts;
  label tags as heuristic and attention as pooling weights. Surface all three
  seeds for cases and mark the interpretation cells as awaiting human review.
- **Step 4: Run the report tests and the ablation tests; expect all passing.**
  Assert no test IDs/labels are present, singleton coverage is visible, the output
  states validation reuse/input-distribution limitations, and undefined intervals
  are not represented as zero.
- **Step 5: Commit** as `feat: summarize paired ablations and qualitative cases`.

### Task 4: Add the CLI, execute the frozen study and document findings

**Files:** extend `models/ablation.py`, `tests/modeling/test_ablation.py`;
create `reports/attention_ablation.md`; update the two README indexes.

**Interfaces:** `main() -> None`, invoked as `python -m models.ablation --run PATH
--output PATH`. Optional `--lexicon PATH` defaults to the existing v1 file;
randomness and checkpoint seeds are fixed by this plan, not tuned via the CLI.

- **Step 1: Add a failing CLI integration test** using Task 1's persisted
  fixture. Assert a fresh directory contains `manifest.json`, `segments.csv`,
  `predictions.csv`, `effects.csv`, `summary.json`, `cases.csv`,
  `case_deletions.csv`, `REPORT.md` and `cases.md`. Reusing the output directory
  must fail. Input file hashes must be identical before/after the command.
- **Step 2: Run** `uv run --offline --locked --extra models --extra dev pytest tests/modeling/test_ablation.py -q`; expect the missing CLI test to fail.
- **Step 3: Implement CLI orchestration.** Validate input compatibility and
  reproduce all six full predictions before reserving output. Invoke Tasks 2–3;
  for selected cases, run each single-segment deletion for both model families
  and all three seeds using the same fixed-position inference, recording the
  prediction and original weight. Write the exact settings, source digests,
  lexicon digest, Git revision, environment versions, verification differences,
  coverage and output hashes to the manifest. Never overwrite an existing run.
- **Step 4: Run the full suite** with
  `UV_CACHE_DIR=/tmp/cs577-uv-cache uv run --offline --locked --extra models --extra dev pytest -q`.
  Expect all tests passing, including the 276 existing tests. Commit tested code
  as `feat: add reproducible attention ablation analysis command`.
- **Step 5: Execute the prespecified study** (after implementation review):

  ```bash
  uv run --offline --locked --extra models python -m models.ablation \
    --run outputs/runs/2025/history_attention_regression_answers_extended_all_v1 \
    --output outputs/analyses/attention_ablation_regression_answers_v1
  ```

  Expect full-prediction differences <=1e-5, 995 validation rows/30 events,
  992 deletion-eligible interviews and three unchanged singleton records for
  this frozen source; report rather than conceal any unexpected cohort mismatch.
- **Step 6: Review the measured output.** Recompute metrics from exported
  predictions, confirm exact cohort pairing, verify original hashes again and
  read all selected interview passages. Fill the qualitative interpretations
  from the actual cases; do not infer psychological states as facts. Write
  `reports/attention_ablation.md` with the primary contrasts, length-control
  caveat/sensitivity, useful and harmful passages, seed variability, limitations
  and source manifest. A null result satisfies the objective.
- **Step 7: Link the measured report and reproduction command** from
  `reports/README.md` and `models/README.md`; commit as
  `docs: report attention ablations and qualitative prediction errors`.

## Plan self-review and handoff

The plan maps the design to four independently checkable deliverables: saved-model
verification, matched perturbations, paired analysis and a measured report. The
five review risks each have explicit tests. All consumers use the interfaces
defined above. No new encoder, training recipe, category extractor or player
shuffle is part of this work.

Implementation, frozen-study execution, measured-output review and report writing
are complete. Generated artifacts remain in the ignored local analysis directory;
the committed report records their manifest digest and reproduction requirements.
The interview-timing audit flag is documented as follow-up work, not a change to
the frozen cohort or a prerequisite for merging this diagnostic study.
