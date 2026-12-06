# Final test plan

Spec: [2026-12-06-final-test-design.md](../specs/2026-12-06-final-test-design.md).

## Task 1: Freeze (before any test output)

- [x] Write the spec: models, comparisons, populations, expectations, limitations.
- [x] Six final configs in `models/configs/final/` from the active recipes (`development_only: false`, fixed outputs, no `output_template`).
- [x] `models/final_test.py`: `freeze`, `run` (hash check, LOCK.json, one-time), `summarize` (two populations, event bootstrap).
- [x] Tests: `tests/modeling/test_final_test.py`.
- [x] `python -m models.final_test freeze` (2026-12-06T10:56:20Z).
- [x] Timing and limitations note: `reports/limitations.md`.

## Task 2: Run once

- [x] `python -m models.final_test run` (started by the user 2026-12-06; all six completed).
- [x] `python -m models.final_test summarize`.

## Task 3: Report

- [x] `reports/final_test.md`: results against the pre-stated expectations, both populations, intervals.
- [ ] Update `reports/README.md`, `README.md`, and the `proposal.md` status banner; archive the final configs.
