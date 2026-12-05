# Tournament screening toggle

The user supplied a 325-event CSV and its AI-assisted scheduling-screen methodology, then explicitly requested continuing implementation with a switch between excluding flagged events and including all tournaments, with results written up. The prior history work is pushed as `feature/player-history` at `68acaa6`. Work continues in the same isolated worktree; uncommitted main-worktree decisions and manual validation records remain untouched.

The supplied CSV has 95 `yes` and 230 `no` flags. All IDs/names/years match the existing 325-row inventory. Within the frozen 2015–2020 modeling snapshot, the filter removes 51 events/1,837 examples and keeps 126 events/4,958 examples. These are user-supplied heuristic decisions, not independently verified interview errors. A `no` means no confirmed exception identified, not proof of an uninterrupted or correctly labeled event. Same-day delays that did not change date-to-round mapping are outside the supplied exclusion rule.

## Approach and scope

Use a training-time row mask on the immutable `2015_2020_history_v2` snapshot. This directly supports the requested toggle, preserves split membership and source hashes, and reuses the existing embedding cache through its normal identity checks. A separate filtered snapshot would duplicate immutable inputs and require unnecessary cache transformation. Rebuilding/reassigning splits would confound the comparison and is outside scope. The user has authorized proceeding; these implementation details are the implementer's choices.

- `tournament_filter="all"` is the backward-compatible default: all already-eligible snapshot events, not reinstatement of previously rejected formats, absent examples, or later years.
- `tournament_filter="screened"` requires `tournament_exclusions` pointing to a CSV with `event_key,event_id,year,tournament,exclude` and removes every `exclude=yes` event before task selection, fitting, tuning, prediction, and exported labels.
- CLI flags `--tournament-filter {all,screened}` and `--tournament-exclusions PATH` override config values. A new run directory is required for either mode.
- Copy the original supplied CSV byte-for-byte into `data/decisions/pga_tournament_exclusions.csv`; preserve the supplied methodology and its caveats alongside it. Do not overwrite human validation files or collector decisions.
- Reject missing/duplicate identities, inconsistent key/year/name fields, unsupported flags, ID/year mismatches, and incomplete coverage of the prediction snapshot. Extra policy rows outside the snapshot are allowed and do not create prediction examples. Check all supplied identities against the local inventory during import.
- Read/hash policy bytes together, freeze the hash in run config, copy the exact policy into each configured run, and recheck before publishing predictions. Produce a per-event cohort audit and mode/count provenance; identity/count audits may include saved test membership but no test outcomes.
- Apply one aligned mask to example rows, labels, text, and frozen embeddings. Fail if screening leaves no training or validation rows. Existing model support constraints remain; test both regression and classification, and verify shared preparation is also used by neural models.
- Historical features and their reference pool remain unchanged. The filter concerns interview alignment, not the validity of completed historical stroke records. Excluded validation/test events stay excluded from the reference pool; never promote their scores into training history after removing their interviews.

## Experiments and report

Run 16 bounded linear fits: two screening modes × regression/classification × current, current+history, current+text, current+history+text. Keep the frozen snapshot, answer embeddings, 8/50 history windows, feature definitions, and alpha/C grids identical. All configurations use `development_only=true`; later-year model outcomes and test predictions/labels/metrics stay unopened. The all-mode outputs must reproduce the previous history comparison exactly.

Report inventory and modeling retention separately, counts by year/split/stage, per-mode validation metrics, regression pre/post results, classification class balance, and matched feature comparisons. Also evaluate saved all-mode predictions on the retained validation subset to distinguish composition changes from refitting/tuning on retained events. Different validation cohorts do not identify a causal accuracy benefit from screening. Preserve prior artifacts/reports and label new results heuristic and exploratory.

Completion: tested/configurable filtering, versioned input and methodology, reproducible all/screened results, a written report, and commits pushed to the existing feature branch. No new final holdout, new text extraction, or data-validation changes on main.
