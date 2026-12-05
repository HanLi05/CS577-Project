# Historical Player Statistics Implementation Plan

**Completed 2026-12-02.** All six tasks are implemented on `feature/player-history`; see the [development results and artifact record](../../../reports/player_history.md). The final snapshot is v2, all eight validation-only comparisons are complete, and all review findings are addressed. The source-policy and new-cohort rulings are documented in the report.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. The user subsequently authorized implementation on the separate `feature/player-history` branch.

**Goal:** Add prior-tournament player-scoring history and determine whether it strengthens the statistical baseline and changes the measured contribution of interview text.

**Architecture:** Build a score-only historical corpus independently of interview selection. Enrich an immutable development snapshot with date-filtered rolling features, preserving its rows, targets, and saved splits. Extend the existing numeric transformer through an explicit feature-set option and run matched linear comparisons with test reporting disabled.

**Tech Stack:** Existing Python 3.12+, pandas/PyArrow, HTTP cache, NumPy, and the modeling branch's pinned scikit-learn dependencies. Reuse frozen SentenceTransformers embeddings for the controlled language comparison; no new modeling framework.

**Spec:** [Proposed design](../specs/2026-12-01-player-history-design.md)

## Global constraints

- Implementation base: `feature/golf-models` at `88498fa`, not the active `main` checkout. Preserve the user's existing edits to event decisions and `data/validation/`.
- Planning does not approve changes to event eligibility or select a new final holdout. Consume the eventual eligibility policy; use synthetic/development data in the meantime.
- First development comparison stays within 2015–2020; warm-up starts in 2013. Do not inspect later-year model outcomes.
- Windows are 8 and 50 eligible prior rounds; variability is sample standard deviation (`ddof=1`) over up to 50 rounds.
- History excludes the current event and requires `completion_date < min(interview_date, current_event_start_date)`.
- The historical reference pool includes training events and eligible events outside the prediction snapshot. Exclude saved validation/test events from that pool for all examples, preventing their outcomes from entering later training features under the random split.
- Preserve all example IDs/order, original targets/current features, and saved event split assignments during enrichment. Keep zero-history players.
- Fit imputation, scaling, and model parameters on training rows; tune only on validation. Default new runs to `development_only=true`.
- Use a new directory for every history corpus, enriched snapshot, embedding cache, and experiment run. Never bypass existing hash checks or overwrite historical artifacts.

## Review focus

1. Source events without interviews, cross-year duplicates, or nonstandard formats: broader history must not depend on interview availability or silently mix incompatible scoring. Task 1.
2. Same-day completion, disrupted schedules, earlier pre-event interviews, or future score changes: eligibility must follow the recorded cutoff, with uncertainty visible. Task 2.
3. No/short history or entirely missing training columns: preserve rows, explicit missingness, and stable feature dimensions. Tasks 2 and 4.
4. Changed cohort or added numeric columns: preserve split membership and invalidate affected embedding caches honestly. Task 3.
5. Existing automatic test reporting: development runs must not export test predictions/labels/metrics, and old defaults must still work. Task 5.

## File structure

Paths below refer to the modeling branch, where `models/` exists.

| File | Responsibility |
| --- | --- |
| Create `models/history_sources.py` | Annual scoring inputs, source-event policy, complete-round aggregation, corpus manifest |
| Create `models/history.py` | As-of rolling features, provenance, snapshot enrichment CLI |
| Modify `models/features.py` | Explicit current/history/combined numeric column selection |
| Modify `models/dataset.py` | Filter task rows for development-only runs without changing frozen splits |
| Modify `models/train.py`, `models/evaluate.py` | Feature-set configuration and development-only reporting |
| Create `data/decisions/history_events.csv` during implementation | Versioned source-event eligibility/date decisions, separate from manual validation facts |
| Create `tests/modeling/test_history_sources.py`, `test_history.py`, `test_history_runs.py` | Source, timing, snapshot, and no-test-output checks |
| Extend `tests/modeling/test_models.py`, `test_dataset.py` | Training-only transformations and compatibility |
| Add eight `models/configs/history_*.json` configurations | Fixed current/history × no-text/text comparisons for regression and classification |
| Modify `models/README.md`; create `reports/player_history.md` | Reproduction, coverage, assumptions, and measured development results |

## Task 1: Create the historical scoring corpus

**Interfaces**

- `models/history_sources.py::load_annual_scores(root: Path, years: list[int], offline: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, dict]` returns holes, schedules, and input provenance using `Cache`, `release_assets`, and `fetch_asset`.
- `build_history_rounds(holes: pd.DataFrame, events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]` returns valid relative-score rows and an exclusion audit.
- Event policy columns: `event_id`, `tournament`, `start_date`, `completion_date`, `decision` (`include/exclude/pending`), `format_status`, `course_status`, `date_status`, `evidence`, `reason`. Only explicitly eligible rows with established completion dates enter history. Reuse known event exclusions; source-date provenance cannot be invented.
- History columns: `event_id`, `player_id`, `round`, `strokes`, `field_mean`, `relative_score`, `field_size`, `completion_date`. All IDs remain strings. Corpus output includes a frozen copy of the event policy, input hashes, and exclusion counts.

- [ ] Create failing offline fixtures for a non-interviewed golfer contributing to a field mean: strokes 68 and 72 must produce mean 70 and relative scores -2 and +2. Assert full-field aggregation is independent of interview IDs and split labels.
- [ ] Add fixtures asserting exact cross-year duplicates are deduplicated, conflicting player-round records raise, incomplete rounds are omitted, and pending/unsupported event policies cannot enter history. At least two complete golfers are required per event-round.
- [ ] Run `uv run --extra models --extra dev pytest tests/modeling/test_history_sources.py -q`; confirm failures concern missing functionality.
- [ ] Implement the interfaces and a `python -m models.history_sources` CLI with `--root`, `--start-year`, `--end-year`, `--events`, `--output`, and `--offline`. Reuse existing complete-round rules; synthesize an internal event key from ESPN ID only when calling the existing aggregator. Do not collect new transcripts.
- [ ] Generate the candidate source-event inventory automatically, then resolve eligibility/date exceptions. Audit 2013–2014 availability and coverage before downloading only the missing warm-up assets. Known multi-course/format/date uncertainties remain excluded or pending; do not silently substitute unreviewed inputs.
- [ ] Run source tests and verify corpus coverage/exclusion counts by year. Commit only this task's code/tests and supported decision records; keep downloaded/generated assets ignored.

**Deliverable:** versioned score-history corpus with reproducible full-field relative scores and explicit scope/date evidence. The 261 observed 2015–2020 source events are candidates, not a required inclusion count.

## Task 2: Calculate past-only rolling features

**Interfaces**

- `models/history.py::history_features(examples: pd.DataFrame, interviews: pd.DataFrame, events: pd.DataFrame, rounds: pd.DataFrame, splits: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]` returns exactly one feature row per input interview, in input order, plus source-round provenance. `splits` is the full saved event mapping, joined to ESPN IDs through snapshot events; never infer it from a task-filtered subset.
- Output predictors: `history_mean_8`, `history_mean_50`, `history_std_50`, `history_n_rounds`, `history_missing`, `history_std_missing`, keyed by `interview_id`.
- Provenance records `interview_id`, source `(event_id, player_id, round)`, source split/unassigned status, cutoff, completion date, and whether the round contributes to each rolling window. Source rounds contributing to the available-history count remain traceable. The manifest records the reference-pool policy and event exclusions.

- [ ] Write failing fixtures for the exact moments: relative scores `[-2, 2]` give both means 0, standard deviation `sqrt(8)`, count 2, and missing flags 0. For values `0..59`, last-8 mean is 55.5 and last-50 mean is 34.5.
- [ ] Test no history (NaN means/std, count 0, both flags 1), one round (valid mean, NaN std), row-order stability, and same-player/different-event joins. Unresolved completion-date ties across two source events for one player must raise an actionable error.
- [ ] Add cutoff assertions: completion equal to the cutoff is excluded; an earlier pre-tournament interview can have less history; post-round examples share the pre-event history block; changing current or future scores never changes earlier historical features. A valid score remains usable even without an interview or subsequent target.
- [ ] Add a random-split fixture with a held-out event earlier than a training event. Mutating the held-out event's raw scores must not change any reference-pool history feature; an eligible earlier score-only event must contribute. Use the complete saved event mapping even when testing classification's smaller row subset.
- [ ] Run `uv run --extra models --extra dev pytest tests/modeling/test_history.py -q` and confirm expected failures.
- [ ] Implement explicit date comparisons and deterministic rolling windows. Do not calculate historical means after joining to the prediction cohort; do not use future model labels or nominal round dates as completion evidence.
- [ ] Rerun history tests; inspect provenance for the boundary fixtures. Commit the feature calculator and tests.

**Deliverable:** small historical feature block with auditable cutoff enforcement and no row loss from missing history.

## Task 3: Enrich a frozen snapshot without changing the experiment

**Interfaces**

- `models/history.py::extend_snapshot(source: Path, history: Path, output: Path) -> dict` consumes the corpus from Task 1, calls Task 2, and writes a new snapshot/manifest.
- CLI: `python -m models.history --snapshot SOURCE --history CORPUS --output NEW_SNAPSHOT`.
- Preserve the source `prediction_dataset.parquet` columns plus new features, unchanged `interviews.parquet`, `scores.parquet`, `event_splits.csv`, and existing audit files. Add `history_provenance.parquet`, frozen source-event policy, and a new manifest referencing the full parent manifest and hashes.

- [ ] Test exact equality of original columns, ID order, target values, current statistics, and split mappings before/after enrichment. Refuse duplicate/missing interview joins, missing current-event dates, mismatched event IDs, and an existing output path.
- [ ] Test that changing a history asset/policy changes the manifest hashes. Verify existing snapshot files remain byte-identical. Enrichment must never call `assign_splits()`.
- [ ] Run `uv run --extra models --extra dev pytest tests/modeling/test_history.py tests/modeling/test_dataset.py -q`; confirm the new snapshot tests fail before implementation.
- [ ] Implement the enrichment/manifest interface. Obtain the exact 2015–2020 source snapshot if available. Otherwise create one separately named development cohort and explicitly give up historical byte-for-byte reproduction; preserve that cohort thereafter.
- [ ] Verify the new numeric columns trigger existing embedding-cache mismatch checks. For text comparisons, generate a new cache with the same frozen encoder/revision, leaving the prior cache intact. Do not change `text_encoder.py` merely to bypass hashes.
- [ ] Rerun snapshot and existing dataset tests. Check source/destination hashes and coverage; commit code/tests/documented artifact paths.

**Deliverable:** immutable enriched snapshot. If event exclusions change in parallel, apply them before choosing this source cohort and rerun every baseline on the resulting cohort.

## Task 4: Add explicit historical feature sets to the baseline

**Interfaces**

- Extend `models/features.py::statistics_transformer(feature_set: str = "current")`; accepted values are `current`, `history`, and `current_history`.
- Extend `build_features(data, text, train, model_names, embeddings, statistics_feature_set="current")`. Existing callers/defaults stay compatible. Every combined text model receives the selected numerical feature set.
- Pass `config.get("statistics_feature_set", "current")` from linear training; unknown values raise. The first milestone supports the new historical configuration for linear models only; fail clearly for an unsupported neural request instead of ignoring the option.

- [ ] Extend tests to assert that default current-only feature selection/transform values remain unchanged, while `current_history` includes exactly the specified six historical columns. Targets, provenance IDs/dates, and raw outcome metadata must never enter the transformer.
- [ ] Add training-only tests: perturb held-out distributions without changing fitted imputation/scaling; keep all-empty training columns with `keep_empty_features=True`, a documented computational fallback, and explicit flags. Confirm zero-history and one-round rows transform to finite arrays of stable dimension.
- [ ] Run `uv run --extra models --extra dev pytest tests/modeling/test_models.py -q`; verify new tests fail as expected.
- [ ] Implement the feature-set options. Impute/standardize means and variability from training rows; scale observed counts and preserve missing flags. The default current-only pipeline must retain its prior behavior.
- [ ] Rerun transformation tests and a tiny synthetic Ridge/logistic fit for all three options. Commit these code/test changes.

**Deliverable:** stronger numerical baseline using the existing fitting/tuning machinery, with an unchanged reference option.

## Task 5: Make development runs omit test outcomes

**Interfaces**

- Add config `development_only: bool = False` for backward compatibility; all new history configs set it to `true`.
- `prepare_task_data(config)` retains the full snapshot for embedding validation, but intersects its existing task mask with train/validation rows before constructing `data`, `text`, `y`, and the returned full-length `keep` mask.
- `train_linear` passes `statistics_feature_set`, exports predictions/labels only for selected rows, and reports class balance only for included splits.
- Adapt `write_run` to report available evaluation splits without assuming a test split. Keep old behavior for old configs. Reject `development_only=true` for unsupported neural paths in this milestone.

- [ ] Add failing tests with conspicuous sentinel test IDs/labels. Assert those IDs/labels and test metric sections never occur in the development run's predictions, report, console metrics, or fitted-model inputs.
- [ ] Assert that changing only test labels leaves training/validation predictions and tuning unchanged; the full-length embedding mask still selects the correct original IDs. Test both regression and classification.
- [ ] Run `uv run --extra models --extra dev pytest tests/modeling/test_history_runs.py tests/modeling/test_dataset.py -q` and confirm failures before implementation.
- [ ] Implement filtering/reporting and explicit unsupported-config errors. Preserve old config behavior, including ordinary test evaluation when requested by existing runs.
- [ ] Rerun these tests plus `test_models.py`; commit this narrowly scoped integration.

**Deliverable:** a development workflow that implements the user's deferred final evaluation without accidentally printing another test result.

## Task 6: Run the bounded comparison and report what changed

**Files:** add eight configs named `models/configs/history_{task}_{variant}.json`, with `task` equal to `regression` or `classification`, and `variant` equal to `current`, `extended`, `current_text`, or `extended_text`. Update `models/README.md`; create `reports/player_history.md`.

- [ ] Prepare all eight configs with an explicit `task`, one frozen snapshot, fixed 8/50 windows, existing alpha/C grids, and `development_only=true`. Use `bert_answers_scaled` as the single fixed frozen text representation in both text variants; do not choose a new representation from outcomes.
- [ ] Run current-only versus current-plus-history Ridge first, then the two matching text configurations. Repeat the same matrix with logistic regression on the existing post-round classification subset. Save a new run directory for each config/task.
- [ ] Verify identical IDs, labels, and splits across matched runs before comparing predictions. Recompute the reference baseline on this exact cohort instead of subtracting a historical published score from a new run.
- [ ] Report coverage and missingness by year, pre/post stage, and available-history count (0, 1–7, 8–49, 50+). Include eligible/excluded source-event counts and warm-up coverage. Do not drop short-history rows to improve metrics.
- [ ] Report validation MAE/RMSE separately for pre/post and overall; classification macro-F1/ROC-AUC plus class balance. Report both history's increment over the current-only baseline and text's increment over each baseline. If adding paired event-bootstrap intervals, make the helper accept `split="validation"` explicitly and label their selection-conditional interpretation.
- [ ] Run `uv run --extra models --extra dev pytest -q` and verify input snapshot/cache hashes remain intact. Record tested code revision, manifests, exact commands/configs, limitations, and results in `reports/player_history.md`; commit only source/config/report changes.

**Completion:** a reviewable history-enriched snapshot and development report, regardless of whether accuracy improves. No newly selected final holdout, later-year evaluation, forward-looking extraction, attention rerun, or fine-tuning is required for this milestone.

## Execution order and dependencies

Tasks 1 → 2 → 3 supply the dataset. Tasks 4 and 5 supply model integration, and Task 6 depends on all of them. Synthetic implementation and tests do not require finishing the tournament-disruption review. Real-data claims require a documented source-event/date policy and a fixed prediction cohort; if either remains unsettled, label any existing-cohort run exploratory and do not present it as a corrected final experiment.
