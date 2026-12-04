# Archived experiment recipes

These JSON files preserve their original contents, input paths, model settings,
and output paths. They support historical reproduction. For new comparisons,
use the [seven active recipes](../README.md) with arbitrary year selection.

| Directory | Recipes |
|---|---|
| [2015_2020/](2015_2020/) | 35 original baseline, history, language, attention, and screening configs |
| [2015_2025/](2015_2025/) | 30 exact expanded-study recipes previously stored in `models/configs/2025/` |

Commands run from the repository root. For example:

```bash
uv run --extra models python -m models.train \
  --config models/configs/archive/2015_2020/history_language_regression_extended.json \
  --output outputs/runs/reproduce_2015_2020
```

Use fresh output paths. The existing datasets, caches, and results have not moved.
Old baseline recipes may report historical test metrics; history and expanded
recipes use validation-only evaluation. A year toggle on an active recipe is a
new comparison, not a promise to reproduce an archived metric exactly.

Full reproduction commands: [HISTORICAL.md](../../HISTORICAL.md).
