"""Test scoring of the saved frozen vs fine-tuned MiniLM checkpoints (experiment 5).

Applies the `frozen_*` and `finetune_top2_*` checkpoints written by
`models.train --config models/configs/finetune_{task}.json` to the test split, without
retraining. Each checkpoint keeps its training-fitted statistics transform, its
validation-selected epoch and (classification) its validation-selected threshold.
Validation predictions are recomputed first and compared with the saved run to check
that the checkpoints load correctly. The linear statistics reference comes from the
final test run (`outputs/final_test/linear_{task}`).

  uv run --extra models python -m models.finetune_test [--output outputs/final_test/finetune]
"""
import argparse
import copy
import json
import pickle
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import regression_metrics, classification_metrics
from .final_test import primary_metric, UNSEEN_FROM

RUNS = {'regression': Path('outputs/runs/2015_2025/finetune_regression_answers_current_history_all'),
        'classification': Path('outputs/runs/2015_2025/finetune_classification_answers_current_history_all')}
LINEAR = {'regression': Path('outputs/final_test/linear_regression'),
          'classification': Path('outputs/final_test/linear_classification')}
OUTPUT = Path('outputs/final_test/finetune')
CONDITIONS = ('frozen', 'finetune_top2')
SEEDS = (42, 43, 44)
PAIRS = [('finetune_top2', 'frozen'), ('frozen', 'statistics'), ('finetune_top2', 'statistics')]


def score_task(task, run, linear, device):
    """Validation and test predictions of every saved checkpoint, plus a validation load check."""
    import torch
    from torch.utils.data import DataLoader
    from .dataset import prepare_task_data
    from .finetune import (FineTuneModel, Interviews, load_encoder, make_collate, restore_state,
                           set_trainable, tokenize_interviews, DEFAULTS)
    config = json.loads((run / 'config.json').read_text())
    config['development_only'] = False  # include test rows; nothing is fitted on them
    _, data, text, _, y = prepare_task_data(config)
    # models.pkl is this project's own trusted local training artifact.
    with (run / 'models.pkl').open('rb') as stream:
        saved = pickle.load(stream)
    stats = saved['transform'].transform(data).astype(np.float32)
    rows = np.flatnonzero(data.split.isin(['validation', 'test']).to_numpy())
    base = load_encoder()
    initial = copy.deepcopy(base.state_dict())
    tokenized, truncation = tokenize_interviews(
        text.iloc[rows], base.tokenizer, config.get('representation', 'answers'),
        int(config.get('max_segments', DEFAULTS['max_segments'])),
        int(config.get('max_tokens', DEFAULTS['max_tokens'])))
    tokens = {int(i): t for i, t in zip(rows, tokenized)}
    regression = task == 'regression'
    autocast = dict(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda')
    loader = DataLoader(Interviews(rows, tokens, stats, np.zeros(len(data), dtype=np.float32)),
                        batch_size=16, shuffle=False, collate_fn=make_collate(base.tokenizer), num_workers=0)
    predictions = data[['interview_id', 'event_key', 'stage', 'split', 'year']].iloc[rows].copy()
    predictions['year'] = predictions['year'].astype(int)
    predictions['label'] = y[rows]
    for condition in CONDITIONS:
        for seed in SEEDS:
            name = f'{condition}_{seed}'
            state = torch.load(run / f'{name}.pt', map_location='cpu', weights_only=False)
            base.load_state_dict(initial)
            set_trainable(base, state['train_layers'])
            model = FineTuneModel(base, state['stats_dim'], width=state['architecture'].get('width', 64),
                                  dropout=state['architecture'].get('dropout', 0.1))
            restore_state(model, state['trainable_state'])
            model.to(device).eval()
            ids, values = [], []
            with torch.inference_mode(), torch.autocast(**autocast):
                for batch, counts, numeric, _, index in loader:
                    batch = {k: v.to(device) for k, v in batch.items()}
                    out = model(batch, counts, numeric.to(device), encoder_grad=False).float()
                    out = out * state['target_scale'] + state['target_mean'] if regression else torch.sigmoid(out)
                    ids.extend(index.tolist())
                    values.extend(out.cpu().numpy().tolist())
            ordered = pd.Series(values, index=ids).loc[rows].to_numpy()
            if regression:
                predictions[name + '__prediction'] = ordered
            else:
                predictions[name + '__probability'] = ordered
                predictions[name + '__prediction'] = (ordered >= state['threshold']).astype(int)
            model.to('cpu')
            print(f'{task} {name} scored', flush=True)
            if device.type == 'cuda':
                torch.cuda.empty_cache()
    check = load_check(predictions, pd.read_csv(run / 'predictions.csv'), regression)
    test = predictions[predictions.split == 'test'].reset_index(drop=True)
    reference = pd.read_csv(linear / 'predictions.csv')
    reference = reference[reference.split == 'test'].set_index('interview_id')
    if set(reference.index) != set(test.interview_id):
        raise ValueError(f'Test rows differ from the final-test run in {linear}')
    for suffix in ['prediction'] if regression else ['prediction', 'probability']:
        test[f'statistics__{suffix}'] = reference.loc[test.interview_id, f'statistics__{suffix}'].to_numpy()
    return test, check, truncation


def load_check(predictions, saved, regression):
    """Recomputed validation predictions versus the saved run's predictions.csv."""
    saved = saved.set_index('interview_id')
    validation = predictions[predictions.split == 'validation'].set_index('interview_id')
    check = {}
    for condition in CONDITIONS:
        for seed in SEEDS:
            name = f'{condition}_{seed}'
            column = name + ('__prediction' if regression else '__probability')
            diff = np.abs(validation[column] - saved.loc[validation.index, column])
            check[name] = dict(max_abs_diff=float(diff.max()), mean_abs_diff=float(diff.mean()))
            if not regression:
                check[name]['label_agreement'] = float(
                    (validation[name + '__prediction'] == saved.loc[validation.index, name + '__prediction']).mean())
    return check


def summarize(task, test, draws=2000, seed=42):
    """Seed-mean metrics and event-clustered bootstrap intervals, all test and unseen 2021+ events."""
    groups = {c: [f'{c}_{s}' for s in SEEDS] for c in CONDITIONS}
    groups['statistics'] = ['statistics']
    primary = 'MAE' if task == 'regression' else 'macro_F1'
    secondary = ['RMSE'] if task == 'regression' else ['ROC_AUC', 'accuracy']
    result = {}
    for population, rows in {'all_test': test, f'unseen_{UNSEEN_FROM}_plus': test[test.year >= UNSEEN_FROM]}.items():
        rows = rows.reset_index(drop=True)
        if rows.empty:
            continue
        models = {}
        for key, members in groups.items():
            metrics = pd.DataFrame([
                regression_metrics(rows.label, rows[m + '__prediction']) if task == 'regression' else
                classification_metrics(rows.label, rows[m + '__probability'], prediction=rows[m + '__prediction'])
                for m in members])
            models[key] = {m: dict(mean=float(metrics[m].mean()), sd=float(metrics[m].std(ddof=0)))
                           for m in [primary] + secondary}
        events = rows.event_key.to_numpy()
        index = [np.flatnonzero(events == e) for e in pd.unique(events)]
        label = rows.label.to_numpy()
        values = {k: [rows[m + '__prediction'].to_numpy() for m in ms] for k, ms in groups.items()}
        rng = np.random.default_rng(seed)
        samples = {k: [] for k in groups}
        for _ in range(draws):
            take = np.concatenate([index[i] for i in rng.integers(0, len(index), len(index))])
            if task == 'classification' and len(np.unique(label[take])) < 2:
                continue
            for k, cols in values.items():
                samples[k].append(np.mean([primary_metric(task, label[take], c[take]) for c in cols]))
        samples = {k: np.array(v) for k, v in samples.items()}
        paired = [dict(comparison=f'{a} - {b}', metric=primary,
                       difference=models[a][primary]['mean'] - models[b][primary]['mean'],
                       interval_95=np.quantile(samples[a] - samples[b], [.025, .975]).tolist())
                  for a, b in PAIRS]
        result[population] = dict(rows=len(rows), events=len(index), models=models, paired=paired)
    return result


def markdown(summary):
    lines = ['# Frozen vs. fine-tuned MiniLM: test summary', '',
             f"Generated {summary['generated_at']}. Seed mean ± SD; intervals: 95% event bootstrap.", '']
    for task, entry in summary['tasks'].items():
        for population, r in entry['results'].items():
            metrics = list(next(iter(r['models'].values())))
            lines += [f'## {task}: {population} ({r["rows"]} rows, {r["events"]} events)', '',
                      '| Model | ' + ' | '.join(metrics) + ' |', '|---|' + '---:|' * len(metrics)]
            for key, m in r['models'].items():
                lines.append(f'| {key} | ' + ' | '.join(f"{m[x]['mean']:.4f} ± {m[x]['sd']:.4f}" for x in metrics) + ' |')
            lines += ['', f"| Comparison | Δ{r['paired'][0]['metric']} | 95% interval |", '|---|---:|---:|']
            for p in r['paired']:
                low, high = p['interval_95']
                lines.append(f"| {p['comparison']} | {p['difference']:+.4f} | [{low:+.4f}, {high:+.4f}] |")
            lines.append('')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--draws', type=int, default=2000)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f'{args.output} exists; results are never overwritten (use --output PATH)')
    for task in RUNS:
        for path in [RUNS[task] / 'config.json', LINEAR[task] / 'predictions.csv']:
            if not path.is_file():
                raise SystemExit(f'Missing {path}: run experiment 5 and the final test first (see README.md)')
    import torch
    from .device import resolve_device
    device = resolve_device('auto')
    args.output.mkdir(parents=True)
    summary = dict(generated_at=datetime.now(timezone.utc).isoformat(timespec='seconds'), device=str(device),
                   note='Saved experiment-5 checkpoints (frozen, finetune_top2; seeds 42-44) applied to the '
                        'test split; nothing retrained.', tasks={})
    torch.set_num_threads(4)
    for task in RUNS:
        test, check, truncation = score_task(task, RUNS[task], LINEAR[task], device)
        test.to_csv(args.output / f'{task}_test_predictions.csv', index=False)
        summary['tasks'][task] = dict(load_check_validation=check, tokenization=truncation,
                                      results=summarize(task, test, draws=args.draws))
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2))
    (args.output / 'summary.md').write_text(markdown(summary))
    print(markdown(summary))


if __name__ == '__main__':
    main()
