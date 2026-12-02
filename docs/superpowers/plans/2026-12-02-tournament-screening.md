# Tournament Screening Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans inline, with one final independent review. The user explicitly requested implementation and results; preserve the existing isolated worktree and push authorization.

**Goal:** Make the supplied event exclusion list an explicit all/screened toggle and report bounded validation comparisons.

**Architecture:** Validate an immutable policy CSV, join by event identity, and compose a full-snapshot mask with existing development/task masks. Record per-run policy hashes and cohort audits while preserving snapshots, splits, historical features, and embedding caches.

**Tech Stack:** Existing Python, pandas/NumPy, scikit-learn, pytest, and frozen answer embeddings; no new dependencies.

**Spec:** [Design](../specs/2026-12-02-tournament-screening-design.md)

## Global constraints

- Work on `feature/player-history` from `68acaa6`; leave main's uncommitted validation/decision changes untouched.
- Default mode `all`; `screened` removes only `exclude=yes` rows from existing eligible examples. Never resurrect absent events or reassign splits.
- Keep `2015_2020_history_v2` inputs and history unchanged; use only train/validation outcomes and fresh output directories.
- The supplied CSV is an AI-assisted heuristic filter, not independent verification. Preserve it and the user's methodology without inventing per-event evidence.
- One cohort mask must align examples, labels, interview text, and embeddings; policy identities/hash/coverage must be checked before output publication.

## Review focus

1. Typo, duplicate, missing coverage, or wrong event ID must fail instead of silently retaining/excluding the wrong edition (Task 1).
2. Entire-event removal must retain order/splits and align embedding positions for pre/post and development masks (Tasks 1–2).
3. Dropping held-out interviews must not release their outcomes into historical features (Task 2).
4. Excluded training/validation targets must not influence fitted transforms, parameters, or tuning; empty splits must fail (Task 2).
5. Policy mutation must not produce a run claiming a different filter; all mode and legacy defaults must remain numerically identical (Tasks 1–3).

## Task 1: Validated screening policy and data mask

**Files:** create `models/screening.py`, `tests/modeling/test_screening.py`; modify `models/dataset.py`; add CSV and methodology under `data/decisions/`.

**Interfaces:** `load_exclusions(path, expected_sha256=None) -> DataFrame` with source hash in attrs; `event_screening(config, full) -> DataFrame` of per-event identities, counts, flag and selection; `tournament_mask(config, full) -> ndarray[bool]`; `screening_summary(audit) -> dict`.

- [ ] Write failing behavior tests for yes/no filtering, all/default compatibility, invalid mode/flag, duplicates, missing coverage, key/name/year consistency, ID/year mismatch, future policy rows, and policy hash changes. Exercise actual CSV parsing and snapshot preparation.
- [ ] Run `.venv/bin/python -m pytest tests/modeling/test_screening.py -q`; expect missing feature failures.
- [ ] Implement validation and apply the mask in `prepare_task_data` before targets or trainable transforms. Preserve `full` and original-position mask for embedding validation.
- [ ] Run targeted tests plus the complete suite; expect all passing. Commit policy, implementation, and tests.

## Task 2: CLI controls, run provenance, and exclusion isolation

**Files:** modify `models/train.py`, `models/evaluate.py`, `models/README.md`; extend screening tests and add eight `models/configs/screening_{task}_{variant}.json` files.

**Interfaces:** CLI/config options in the design; record frozen policy SHA-256, exact policy copy, `tournament_screening.csv`, and summary under run config. Existing run artifact APIs remain compatible.

- [ ] Write failing real-run tests for CLI override precedence, excluded IDs/test labels absent, paired text/statistic mask alignment, exclusion-target perturbation invariance, required training/validation splits, and policy change before predictions are written. Test both tasks with small real linear fits.
- [ ] Implement controls and provenance, with a final policy-integrity check in `write_run`. Verify shared neural preparation respects the selection mask without adding an architecture experiment.
- [ ] Run targeted tests and the full suite. Commit code, docs, configs, and tests.

## Task 3: Run matched conditions and write results

**Files:** create `reports/tournament_screening.md`; all fitted artifacts go to ignored `outputs/runs/screening_{task}_{variant}_{mode}_v1`.

- [ ] Run the 16 fixed comparisons, with all eight configs set to development-only. Toggle modes using CLI overrides and fresh output names.
- [ ] Verify all-mode predictions match prior v2 runs exactly; verify screened IDs/labels/splits match across feature variants and contain no flagged events or test outputs. Compare all-model predictions on the same retained validation rows to screened refits.
- [ ] Report verified 325/95/230 inventory counts separately from actual model retention, metrics, class balance, pre/post effects, hashes, commands, provenance limits, and unchanged history policy.
- [ ] Run the full locked test suite, `git diff --check`, and source/main hash checks. Commit the report; obtain one independent review, resolve important issues with failing tests, then push without including main's dirty files.
