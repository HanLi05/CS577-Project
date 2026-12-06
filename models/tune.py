"""Validation grid search for neural recipes (proposal: tune learning rate, regularization,
dropout and hidden-layer size on validation data).

Every trial is an ordinary `models.train` run, so screening, year selection, development-only
checks and audit files are identical to hand-launched runs. Trials use the tuning seeds; the
selected setting is written as a recipe with the full seed list for the reported runs.
"""
from pathlib import Path
import argparse
import copy
import csv
import itertools
import json
import subprocess
import sys

LOWER_IS_BETTER = {'MAE', 'RMSE'}


def expand_grid(grid):
    """{'training.learning_rate': [a, b], ...} -> list of {dotted key: value}, in a stable order."""
    if not grid or any(not isinstance(v, list) or not v for v in grid.values()):
        raise ValueError('Grid values must be non-empty lists')
    keys = sorted(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]


def apply_overrides(config, overrides):
    config = copy.deepcopy(config)
    for dotted, value in overrides.items():
        target = config
        *parents, leaf = dotted.split('.')
        for key in parents:
            target = target.setdefault(key, {})
            if not isinstance(target, dict):
                raise ValueError(f'Cannot set {dotted}: {key} is not an object')
        target[leaf] = value
    return config


def default_metric(task):
    return 'MAE' if task == 'regression' else 'macro_F1'


def select_best(rows, metric):
    """Best mean validation metric; ties broken by ROC-AUC / RMSE, then by trial order."""
    if not rows:
        raise ValueError('No completed trials')
    lower = metric in LOWER_IS_BETTER
    secondary = 'RMSE' if lower else 'ROC_AUC'

    def key(item):
        index, row = item
        primary = row[metric] if lower else -row[metric]
        tie = row.get(secondary)
        tie = 0. if tie is None else (tie if lower else -tie)
        return (primary, tie, index)
    return min(enumerate(rows), key=key)[1]


def trial_summary(run, family, metric):
    metadata = json.loads((Path(run) / 'metadata.json').read_text())
    summary = metadata['seed_summary'][family]
    return {name: value['mean'] for name, value in summary.items()} | {f'{metric}_seed_sd': summary[metric]['std']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, help='Base neural recipe (kind attention)')
    parser.add_argument('--grid', required=True, help='JSON object of dotted config keys to value lists')
    parser.add_argument('--output', required=True, help='New directory for trials and the selection')
    parser.add_argument('--pooling', default='mean_pool', choices=['mean_pool', 'attention'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[42], help='Tuning seeds (default 42)')
    parser.add_argument('--final-seeds', nargs='+', type=int, default=[42, 43, 44])
    parser.add_argument('--metric', help='Selection metric (default MAE or macro_F1)')
    args = parser.parse_args()
    base = json.loads(Path(args.config).read_text())
    if base.get('kind') != 'attention':
        raise ValueError('Tuning supports neural attention/mean-pool recipes')
    if not base.get('development_only', False):
        raise ValueError('Tune only development-only recipes; test data must not guide selection')
    grid = json.loads(Path(args.grid).read_text())
    trials = expand_grid(grid)
    metric = args.metric or default_metric(base['task'])
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'grid.json').write_text(json.dumps(dict(base_config=args.config, grid=grid, seeds=args.seeds,
                                                      pooling=args.pooling, metric=metric), indent=2))
    rows = []
    for number, overrides in enumerate(trials):
        run = output / f'trial_{number:03d}'
        config = apply_overrides(base, overrides)
        config.update(pooling=[args.pooling], seeds=args.seeds, output=str(run))
        config.pop('output_template', None)
        path = output / f'trial_{number:03d}.json'
        path.write_text(json.dumps(config, indent=2))
        print(f'Trial {number + 1}/{len(trials)}: {overrides}', flush=True)
        subprocess.run([sys.executable, '-m', 'models.train', '--config', str(path)], check=True,
                       stdout=subprocess.DEVNULL)
        rows.append(dict(trial=number, **overrides, **trial_summary(run, args.pooling, metric)))
        print(f'  validation {metric} {rows[-1][metric]:.4f}', flush=True)
    with (output / 'trials.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    best = select_best(rows, metric)
    selected = apply_overrides(base, {k: best[k] for k in trials[0]})
    selected.update(seeds=args.final_seeds, tuning=dict(grid=str(output / 'grid.json'), trial=best['trial'],
                                                       metric=metric, tuning_seeds=args.seeds))
    (output / 'selected_config.json').write_text(json.dumps(selected, indent=2) + '\n')
    print(json.dumps(dict(selected_trial=best), indent=2))


if __name__ == '__main__':
    main()
