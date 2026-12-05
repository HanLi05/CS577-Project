# Configurable experiment years implementation plan

> **For agentic workers:** Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Support any prediction-year selection, default to 2015–2025, and simplify configs and READMEs.

**Architecture:** Select years in the shared preparation layer, preserving full-snapshot embedding indices and saved splits. Active recipes use one expanded snapshot; archived recipes preserve published experiments. Record selection and derive output names from the resolved experiment.

**Tech Stack:** Python, pandas, argparse, pytest; existing scikit-learn/PyTorch models.

**Spec:** `docs/superpowers/specs/2026-12-03-date-range-cleanup-design.md`

## Global constraints

- Support `--years 2015 2018 2022 2025` and inclusive start/end ranges; reject mixed forms.
- Active defaults are 2015–2025, validation-only, with immutable source history and saved splits.
- Preserve pre-existing working changes and local datasets, caches, and results.
- No model/hyperparameter changes or full experimental rerun.

## Review focus

- Unordered/duplicate year lists must resolve deterministically; invalid types or unavailable years must fail.
- CLI selection must replace configured selection, not accidentally intersect it.
- Screening, task, year, and development masks must preserve text/vector/label alignment.
- Output paths must distinguish year, feature, and screening choices; existing runs must not be overwritten.
- Historical configs and links must survive archival; active preparation must preserve committed splits.

### Task 1: Shared year selection

Files: create `models/years.py`, `tests/modeling/test_years.py`; modify `models/dataset.py`.

Interfaces: `selected_years(config, available)` returns canonical integer years or validates coverage;
`year_mask(config, full)` returns a full-snapshot boolean mask. No selection in legacy configs means all snapshot years.

- [ ] Write and run failing tests for nonconsecutive selection, ranges, invalid inputs, missing years, alignment, empty splits, and screening interaction.
- [ ] Implement common selection and apply it before task fitting while retaining full-snapshot indices.
- [ ] Run focused selection and existing preparation tests.

### Task 2: CLI and active recipes

Files: modify `models/train.py`, dataset/source defaults; create active configs, archive old configs;
extend `tests/modeling/test_years.py` and real run tests.

Interfaces: `resolve_config(config, args)` normalizes CLI overrides and generated output naming;
year audit records per-event year/split, year selection, and final inclusion with config summary counts.

- [ ] Write and run failing CLI tests for precedence, conflicts, paths, audits, and linear/attention filtered fitting.
- [ ] Add year/feature CLI overrides and per-run audit; preserve explicit output paths for legacy configs.
- [ ] Archive exact old recipes; build seven active recipes (two broad linear, two attention, three controls).
- [ ] Change preparation end-year defaults to 2025 and document committed split reuse.
- [ ] Run focused tests plus actual-snapshot selection counts and a small local fit.

### Task 3: Documentation and final verification

Files: root/model/report READMEs, archive READMEs, historical references, this plan.

- [ ] Rewrite active docs around default full coverage, arbitrary years, model/screening choices, preparation and outputs.
- [ ] Repair historical config links without changing published numerical findings.
- [ ] Run full tests, CLI help/example validation, markdown link checks, and `git diff --check`.
- [ ] Obtain an independent final code review and address material findings.

## Execution record

The user approved the design and requested completion. Execute inline without another approval gate.
Work in the existing feature checkout because the task depends on its uncommitted expansion;
a source/documentation baseline was copied to `/tmp/cs577-date-cleanup-baseline` for review.
Do not commit unrelated existing changes or move generated artifacts.
