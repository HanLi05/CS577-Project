# Neural tuning and interpretability plan

> **For agentic workers:** Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Spec:** `docs/superpowers/specs/2026-12-05-tuning-interpretability-design.md`

## Task 1: Code and tests

- [x] `InterviewModel(hidden=...)`; `statistics_feature_set: none` for neural recipes.
- [x] `models/tune.py` and `models/configs/grids/mlp_grid.json`; tests in `tests/modeling/test_tune.py`.
- [x] `models/interpret.py`; tests in `tests/modeling/test_interpret.py`.

## Task 2: Runs and reports

- [x] Grid for both tasks (24 trials each, seed 42). Selected settings saved as
  `mlp_{regression,classification}.json`.
- [x] Tuned MLP and attention at seeds 42–44, with statistics and language-only.
- [x] `reports/mlp_tuning.md`.
- [x] Attention weights, residuals and coefficients; `reports/interpretability.md`.
- [ ] Re-run `interpret weights` if the forward lexicon changes after manual validation.
