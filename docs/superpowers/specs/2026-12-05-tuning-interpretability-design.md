# Neural tuning, language-only models and interpretability

Roadmap 03 had dropped neural tuning and had no language-only neural model. Both
conflict with the proposal:
- "We will tune learning rates, regularization, dropout, and hidden-layer
  dimensions using validation data."
- MLPs use "interview embeddings and optional statistical features."

The proposal also asks for "qualitative error analysis and [to] examine attention
weights alongside language ablation results."

## Approach

- `architecture.hidden` makes the MLP head width configurable (default 32,
  backward compatible).
- `statistics_feature_set: none` trains neural models on language alone. Linear
  recipes reject it, because they list language-only models explicitly.
- `models.tune` expands a JSON grid of dotted config keys and runs each setting as
  an ordinary `models.train` development run (tuning seed 42). It selects by mean
  validation MAE or macro-F1 (ties broken by RMSE or ROC-AUC, then trial order),
  and writes a selected config with seeds 42–44. It refuses non-development recipes.
- The grid is learning rate {1e-4, 3e-4, 1e-3} × weight decay {1e-3, 1e-2} ×
  dropout {0.1, 0.3} × hidden {32, 128}, tuned for the mean-pooling MLP. Attention
  reuses the selected settings so the pooling comparison stays matched.
- `models.interpret` reads development runs only. It provides:
  - attention weights per validation segment, tagged with forward categories,
    summarized as relative weight (1.0 = uniform)
  - residual breakdowns and the largest errors with transcript excerpts
  - top TF-IDF coefficients

## Validation

Tests cover grid expansion, nested overrides, selection direction and ties,
language-only and combined neural runs with a configurable head, rejection for
linear recipes, attention weights summing to one with correct tags, residual and
coefficient tables, and refusal of non-development runs.
