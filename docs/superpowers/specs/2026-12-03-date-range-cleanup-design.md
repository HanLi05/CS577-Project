# Configurable experiment years and repository cleanup

Status: approved, including arbitrary nonconsecutive year selection.

## Intent

Make the expanded 2015–2025 study the normal workflow, with explicit year-range
selection and a smaller, clearer set of supported configs and documentation.
The user's “full 10” refers to the established 2015–2025 period, inclusive.

## Approaches

Recommended implementation choice: filter prediction years from the immutable
expanded snapshot through shared training configuration and CLI arguments.
Two fixed period presets would limit useful date selections; rebuilding snapshots
and embeddings for each selection would add cost and duplicate artifacts.
The user approved this approach with explicit arbitrary-year selection.

## Proposed behavior

- Supported active configs default to the 2015–2025 enriched snapshot and its
  existing embedding caches. Training accepts inclusive `--start-year` and
  `--end-year`, or `--years 2015 2018 2022 2025` for any nonconsecutive selection.
  The list and range forms are mutually exclusive. Omitting both selects every
  year from 2015 through 2025 for active configs.
- A range changes both training and validation membership. Existing event split
  assignments remain fixed. This is not chronological train/test evaluation.
- Apply the year selection through the common data preparation used by linear,
  attention, and diagnostic runs. Keep original embedding positions aligned.
- Preserve past-only history and its frozen source-event exclusions. A prediction
  start year does not discard earlier scoring history. In particular, retain the
  2013–2014 warm-up for the full study.
- Validate ascending integer bounds, available snapshot coverage, and nonempty
  training/validation subsets after all filters. Record bounds and selected
  event/example counts in each run, with an auditable year-selection artifact.
- Keep tournament screening independently selectable. Use range and screening
  mode in default output paths; reject overwrites and retain `--output` overrides.
- Keep explicit legacy config behavior backward compatible; do not silently
  change historical snapshots or their evaluation settings.

Example intended interface (config names to be finalized in implementation):

```bash
# Default: 2015–2025, current statistics plus scoring history.
uv run --extra models python -m models.train --config models/configs/regression.json

# Same experiment settings on 2015–2020 prediction examples.
uv run --extra models python -m models.train --config models/configs/regression.json --end-year 2020

# A later prediction period, with the existing tournament screen.
uv run --extra models python -m models.train --config models/configs/regression.json --start-year 2021 --tournament-filter screened
```

## File organization and documentation

- Consolidate active model recipes under `models/configs/`, removing year and
  screening duplicates from the active interface. Expose current versus
  current-plus-history selection clearly without changing estimator settings.
- Move historical recipes into clearly labeled archive subdirectories, including
  the exact 2025 recipes that produced the published report. Repair references.
  Preserve all existing local datasets, embeddings, model runs, and results.
- Make dataset/source preparation defaults end in 2025. Document preparation
  using the committed split map so the supported full study is reproducible;
  training-time year selection does not rebuild or randomize splits.
- Root README: purpose, default coverage, setup, short run examples, file map.
- Modeling README: default preparation/training, date selection semantics,
  feature/screening choices, outputs, and reproduction links.
- Reports README: lead with expanded results; distinguish earlier reports and
  validation comparisons from historical test results. Keep published numerical
  results unchanged and move lengthy historical command guidance out of the
  primary quick start where useful.

## Scope and verification

This is a workflow refactor, not a new modeling study. Preserve current working
tree edits, model definitions, hyperparameter grids, source policies, and saved
artifacts. Do not rerun the full experimental matrix as part of cleanup.

Test default and explicit ranges, invalid ranges, split preservation, screening
interaction, embedding/text/label alignment, output naming, and development-only
exclusion of test examples. Exercise real small linear and attention runs, check
selection counts on existing snapshots, run the full test suite, and check links
and documented CLI examples. A historical-range run is a new run on the selected
cohort; exact historical reproduction uses the archived recipe and frozen inputs.
