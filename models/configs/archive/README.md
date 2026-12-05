# Archived configs

These files preserve the original recipe contents, input paths, and output paths.
Use [active configs](../README.md) for new experiments and
[historical reproduction](../../HISTORICAL.md) for archived run commands.

| Directory | Contents |
|---|---|
| [2015_2020/](2015_2020/) | 35 baseline, history, language, attention, and screening recipes |
| [2015_2025/](2015_2025/) | 30 expanded-study recipes |

Generated datasets, caches, and results remain at their original local paths.
Override `--output` when repeating a run. Original baseline recipes may evaluate
the previously explored test split; history and expanded recipes use validation only.
