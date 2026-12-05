# Consolidation verification

- 109 tests passed, including the unchanged collection tests.
- Rebuilding the 2015–2020 dataset reproduces every prediction row and event split exactly.
- Refactored Ridge predictions reproduce prior outputs within numerical tolerance.
- Every thresholded binary linear prediction matches its historical counterpart.
- Independent blending reproduces text weight 0.10 and test macro-F1 0.7562456912.
- Shared neural training completed one-epoch smoke runs for regression and classification; the full three-seed neural experiments were not retrained during consolidation.
- Blind audit generation and saved-prediction evaluation remain supported.
- Dependency lock validation passed; a wheel was built and inspected to contain only the packages/configs, without outputs or cached data.
- Tests and numerical parity used the existing local Python environment; a full fresh installation of all optional locked model dependencies was not performed.
- Existing collection source modules and approval script were unchanged. The pre-existing collection decision CSV remains a separate working-tree change.
- No Git staging, commits, pushes or merges were performed by this refactor.

Historical scripts and artifacts were preserved under ignored `outputs/legacy_models/`. The active snapshot and embeddings are under `outputs/datasets/2015_2020/` and `outputs/embeddings/2015_2020/`. These generated files are intentionally not distributed in Git.
