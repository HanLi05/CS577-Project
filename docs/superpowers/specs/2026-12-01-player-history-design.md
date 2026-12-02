# Historical player statistics: proposed design

Status: planning only. This is a proposed design for item 3 of the user's research priorities, not an approved implementation or a new experiment result.

## Intent and boundaries

Test whether interview language adds information beyond an adequate statistical baseline. Add a small, reproducible set of past player-scoring features to the existing Ridge/logistic experiments. The first deliverable is a historical-feature dataset and controlled baseline comparison, not a new neural architecture.

The user proposes dropping disrupted tournament-years instead of repairing individual round assignments, and defers selecting the final evaluation. This plan accommodates an event exclusion policy, but does not implement that research task or choose a final holdout. Feature construction can proceed on synthetic data and existing development events; later-year model evaluation is outside this milestone.

Do not change raw data, manual review records, existing snapshots, historical results, interview selection, targets, or split membership as an incidental part of adding history. A separately cleaned cohort must be a separately versioned snapshot. Existing current-event features remain available as a controlled reference.

## Repository evidence, checked 2026-12-01

- The active checkout is `main` at `081f6f6`; modeling code is in local branch `feature/golf-models` at `88498fa`. Plan implementation against that branch, preserving the current uncommitted event decisions and validation records.
- `models/features.py::statistics_transformer()` selects only `current_relative`, `tournament_average`, and `current_round`.
- `models/dataset.py::build_examples()` constructs targets, excludes missing target/current history, and retains the lowest interview ID per player/event/round. Its exported examples lack `interview_date`; that date is available in the accompanying interviews.
- The existing builder regenerates random event-grouped splits from the event list. Filtering events and rerunning the same seed does **not** preserve old event assignments.
- Branch reports describe a 2015–2020 snapshot with 6,798 examples and 177 events. The exact snapshot and embedding artifacts are not present in this checkout; they must be obtained and checked, not presumed to be reproducible byte-for-byte from today's inputs.
- The cached 2015–2020 annual hole files contain 261 tournament-years with score records; the prepared score table contains 182 of them before modeling eligibility filters. These are source-coverage counts, not counts of eligible, complete, uninterrupted events.
- Cached release metadata lists 2013 and 2014 schedules/hole files, but those four files have not been downloaded locally. Existing 2015–2025 annual score files can be reused.
- Raw holes and schedules use ESPN player/event IDs. The inspected 2024 tee-time file uses a different ID system, so it is not a direct join source.
- The current training/report path calculates and prints test metrics automatically. Merely promising to look only at validation is insufficient for a development-only run.

## Approaches

1. **Prepared scores only:** fastest implementation, but history is limited to tournaments selected for interviews. It misses available past rounds and can make history coverage depend on interview collection.
2. **All eligible annual scoring records — recommended:** aggregate the existing raw annual files independently of interview collection. This adds source eligibility/date work, but addresses the proposal's intended historical control much better.
3. **Published rankings or a fitted player-rating system:** potentially useful later, but introduces a new source, ID mappings, or a separate estimation problem. Exclude from this milestone.

These are assistant recommendations, including the window sizes below; the user has not separately selected those details.

## Historical scoring corpus

Use the existing immutable HTTP cache and the existing complete-round aggregation rules: 18 distinct holes, valid positive integer scores, no conflicting duplicates, regulation rounds 1–4. Deduplicate stable ESPN `(event_id, player_id, round)` keys across annual releases; conflicting records are errors, not averaged values. Player names are display data, never join keys.

Build an independent score-history corpus, including players and tournaments without interviews. Use 2013–2014 as an initial warm-up for 2015 examples. Do not describe this as complete career history or all-tour coverage. Missing earlier/non-PGA history remains a measured limitation.

Materialize an event policy keyed by ESPN event ID. Each event needs an inclusion decision, scoring-format/course eligibility, completion date, date provenance, and exclusion/pending reason. Existing `pga_events.csv` flags cover selected events only; they are not a sufficient policy for additional scoring events. Generate the candidate inventory automatically, reuse known exclusions, and resolve exceptions at event level. Unclassified formats/course layouts and uncertain completion dates stay pending rather than silently passing.

For the first implementation, use individual conventional stroke-play events with a comparable course within each round. Exclude team/match-play/Stableford events and unresolved multi-course or starting-score cases from the history corpus. This is deliberately conservative; course-specific adjustment is a separate extension. Do not reuse raw `skill_rating`, win probabilities, final positions, or supplied derived statistics as input features.

For each eligible event-round, calculate:

`relative_score = strokes - mean(strokes of all complete players in that event-round)`

Calculate this before restricting to interviewed players, model splits, or prediction examples. A player with no interview contributes to the field mean and can have history. A later missing target never removes an otherwise valid historical round. Record field size and exclusions; fewer than two complete players is insufficient.

## Availability and current-event separation

The first version uses **previous tournaments**, leaving rounds in the current tournament to the existing current-event features. For an example, set `history_cutoff = min(interview_date, current_event_start_date)` and include only other events with a trustworthy `completion_date < history_cutoff`. An event completing on the cutoff date is excluded because interview timestamps are unavailable. Post-round examples in the same event therefore share the same historical block; pre-tournament interviews can have an earlier cutoff.

Do not assign history availability as `scheduled_start + round - 1`. Whole-event completion permits use of a disrupted prior event's valid scores only if its actual completion date and scoring eligibility are established. Otherwise exclude that event's history. An interview-cohort exclusion and a score-history exclusion are separate decisions; excluding an interview does not invalidate all historical scores from that tournament.

The schedule documentation supplies end dates but does not establish player completion timestamps. Confirm date semantics, preserve evidence/overrides, and quarantine uncertain dates before publishing an as-of-valid feature snapshot. This is an event-level quality dependency, not a request to review every player's round. Existing current-event full-field averages still inherit the original within-day availability assumptions; this task does not certify those as known at the interview timestamp.

Date cutoffs alone are insufficient with the existing random splits: a later training example could otherwise incorporate a validation/test outcome into its historical features. For this development milestone, form one reference history pool from training events plus eligible events outside the prediction snapshot, excluding every event assigned validation or test from that pool. Apply that same reference-pool rule to every example, in addition to the date cutoff. Full fields remain intact within each eligible source event. Record the coverage lost to this conservative policy. A chronological/online evaluation could later admit additional already-observed results under an explicitly defined protocol; that belongs to the deferred evaluation design.

## Feature definitions

Order eligible player rounds by completion date and regulation-round number. Distinct events with tied completion dates for the same player require resolving the ordering or excluding the ambiguous source records; do not silently use lexical IDs as a chronological claim.

| Column | Definition |
| --- | --- |
| `history_mean_8` | Mean relative score over up to the last 8 eligible prior rounds |
| `history_mean_50` | Mean relative score over up to the last 50 eligible prior rounds |
| `history_std_50` | Sample standard deviation (`ddof=1`) over up to the last 50 eligible prior rounds; missing with fewer than 2 |
| `history_n_rounds` | Number of eligible prior rounds available in this source corpus, not career rounds |
| `history_missing` | 1 when no eligible prior round exists; otherwise 0 |
| `history_std_missing` | 1 when fewer than 2 prior rounds exist; otherwise 0 |

Keep players with zero or short history. Zero history means missing averages/variability and count 0; it does not mean average performance. Impute continuous missing values and fit scaling on training rows only. Preserve all-empty training columns with a documented zero computational fallback and explicit missing indicators, so validation-only history cannot change the feature schema. Counts and missing flags are observed values.

Freeze windows at 8 and 50 for this milestone; do not search them against evaluation results. Record per-example source round IDs, count, cutoff, and latest completion date for auditing.

## Integration and reproducibility

Extend a verified source snapshot into a new directory. Copy its source interviews, scores, event split mapping, and existing example columns unchanged; attach history by unique interview ID. Do not call `assign_splits()` again. Store history data/provenance alongside a manifest containing source snapshot hashes, raw asset hashes, eligibility/date policy hash, code revision, cutoff policy, and windows. Snapshot creation refuses an existing destination.

If the exact earlier snapshot cannot be obtained, create a separately named development snapshot once and run every comparison on it. This is a new experiment cohort, not a reconstruction of the previously reported experiment. Do not include later-year prediction examples merely to substitute for missing local artifacts.

Preserve backward compatibility with `statistics_feature_set="current"`; add `"history"` and `"current_history"`. Numeric selection stays explicit. Historical source IDs, completion dates, targets, and outcome metadata must never be selected as numerical predictors.

An enriched prediction file changes the existing embedding-cache hash even when its text is identical. Initially generate a new embedding cache for the enriched snapshot using the same frozen encoder/revision; do not bypass validation or rewrite old cache metadata. Optimized content-based reuse is optional future work.

## Controlled development comparison

Use the same eligible rows, outcomes, event splits, missing-history policy, hyperparameter grids, and text representation for every comparison. Refit the current-only baseline on that exact cohort; do not attribute a difference from an older, differently filtered run to history.

1. Current-event statistics only (existing reference).
2. Current-event statistics plus history (main addition).
3. Current-event statistics plus the fixed existing frozen answer representation.
4. Current-event statistics plus history plus that same representation.

History-only is a useful optional diagnostic, especially for pre-tournament rows, but is not necessary for the first milestone. Start with Ridge for regression, then logistic classification. Use existing validation-selected alpha/C grids and classification threshold selection. No attention, fine-tuning, new text variant selection, or architecture search.

Add an explicit development-only run option which excludes test rows before feature fitting, predictions, exported labels, and metric reporting. Default new history configs to it. Keep exact snapshot split membership saved for reproducibility. The current test remains exploratory; there is no claim that simply hiding its output makes it untouched again.

Report validation MAE/RMSE overall and separately for pre/post interviews, classification macro-F1/ROC-AUC with class balance, coverage by year/stage, and results by history-length group. Compare paired predictions on the same events. Optional event-bootstrap intervals on validation describe variability conditional on validation selection; they are not a final independent evaluation.

## Acceptance criteria and handoff

- Hand-calculated fixtures establish the full-field means and rolling statistics.
- Editing any future/current-event score cannot change the historical block of an earlier example. Editing a source score from a saved validation/test event cannot change the reference-pool historical features or fitted training transformations.
- No source round violates the recorded cutoff; zero-history rows survive.
- Input example IDs/order, original targets/current statistics, and saved splits are unchanged by enrichment.
- No new history run produces test predictions, test labels, test metrics, or later-year model outcomes by default.
- Existing current-only callers behave as before; all added transformations fit training data only.
- Coverage, unsupported events, missingness, availability assumptions, and artifact hashes are reviewable.

A useful milestone does not require an accuracy improvement. It requires a correctly timed, adequately covered historical baseline and a fair test of the text increment. Final conclusions wait for the event-cleaning and evaluation decisions.

Source references: [golfastR hole-score documentation](https://golfastr.com/reference/load_holes.html) describes full-field historical release files and ESPN IDs; [schedule documentation](https://golfastr.com/reference/load_schedule.html) describes the event/date schema, without certifying actual per-player finish times.
