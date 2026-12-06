"""One-time final test evaluation of frozen configs (spec: docs/superpowers/specs/2026-12-06-final-test-design.md).

freeze     record config hashes in FREEZE.json (refuses to overwrite)
run        train each frozen config once; LOCK.json prevents reruns after test output exists
summarize  test metrics for all test events and the never-inspected 2021+ events, with
           paired event-bootstrap intervals
"""
import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import sha256
from .evaluate import regression_metrics, classification_metrics

FINAL_CONFIGS = Path('models/configs/final')
FINAL_OUTPUT = Path('outputs/final_test')
UNSEEN_FROM = 2021  # earlier studies covered 2015-2020 only
PRIMARY = {'regression': 'MAE', 'classification': 'macro_F1'}
SECONDARY = {'regression': ['RMSE'], 'classification': ['ROC_AUC', 'accuracy']}
NEURAL_FAMILIES = ('mean_pool', 'attention')


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def freeze(configs=FINAL_CONFIGS, note=''):
    path = configs / 'FREEZE.json'
    if path.exists():
        raise FileExistsError(f'{path} exists; the final configuration is already frozen')
    files = sorted(p for p in configs.glob('*.json') if p.name != 'FREEZE.json')
    if not files:
        raise ValueError(f'No final configs in {configs}')
    entries = {}
    for p in files:
        config = json.loads(p.read_text())
        if config.get('development_only', True) or not config.get('output') or config.get('output_template'):
            raise ValueError(f'{p.name}: final configs need development_only false and a fixed output')
        entries[p.name] = dict(sha256=sha256(p), output=config['output'])
    path.write_text(json.dumps(dict(frozen_at=now(), note=note, configs=entries), indent=2))
    return path


def read_lock(output):
    path = output / 'LOCK.json'
    return json.loads(path.read_text()) if path.exists() else {}


def write_lock(output, lock):
    output.mkdir(parents=True, exist_ok=True)
    (output / 'LOCK.json').write_text(json.dumps(lock, indent=2))


def run(configs=FINAL_CONFIGS, output=FINAL_OUTPUT, only=None, train=None):
    """Train each frozen config exactly once. `train(path)` defaults to a models.train subprocess."""
    frozen = json.loads((configs / 'FREEZE.json').read_text())['configs']
    names = list(frozen) if not only else only
    unknown = set(names) - set(frozen)
    if unknown:
        raise ValueError(f'Not frozen: {sorted(unknown)}')
    for name in names:  # check every hash before anything trains
        if sha256(configs / name) != frozen[name]['sha256']:
            raise ValueError(f'{name} changed after freezing')
    train = train or (lambda p: subprocess.run([sys.executable, '-m', 'models.train', '--config', str(p)],
                                               check=True))
    lock = read_lock(output)
    done = []
    for name in names:
        entry = lock.get(name)
        run_dir = Path(frozen[name]['output'])
        if entry and entry['status'] == 'completed':
            print(f'{name}: already completed; final runs are never repeated')
            continue
        if (run_dir / 'predictions.csv').exists():
            raise ValueError(f'{name} already has test predictions in {run_dir}; final runs are never repeated')
        if run_dir.exists():
            # A crash before any test output leaves only setup files; move them aside for the retry.
            run_dir.rename(run_dir.with_name(run_dir.name + f'_failed_{datetime.now():%H%M%S}'))
        lock[name] = dict(status='started', started_at=now(), sha256=frozen[name]['sha256'],
                          output=str(run_dir), attempts=(entry or {}).get('attempts', 0) + 1)
        write_lock(output, lock)
        train(configs / name)
        lock[name].update(status='completed', completed_at=now())
        write_lock(output, lock)
        done.append(name)
    return done


def model_columns(predictions):
    names = sorted({c.split('__')[0] for c in predictions.columns if c.endswith('__prediction')})
    groups = {}
    for name in names:
        family, _, seed = name.rpartition('_')
        key = family if family in NEURAL_FAMILIES and seed.isdigit() else name
        groups.setdefault(key, []).append(name)
    return groups


def metric_values(frame, task, members):
    rows = []
    for name in members:
        if task == 'regression':
            rows.append(regression_metrics(frame.label, frame[name + '__prediction']))
        else:
            rows.append(classification_metrics(frame.label, frame[name + '__probability'],
                                               prediction=frame[name + '__prediction']))
    return pd.DataFrame(rows)


def primary_metric(task, label, values):
    """Fast primary metric for bootstrap draws: MAE, or macro-F1 over classes {0, 1}."""
    if task == 'regression':
        return np.abs(label - values).mean()
    scores = []
    for cls in (0, 1):
        tp = np.sum((values == cls) & (label == cls))
        fp, fn = np.sum((values == cls) & (label != cls)), np.sum((values != cls) & (label == cls))
        scores.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.)
    return float(np.mean(scores))


def bootstrap(frame, task, groups, pairs, draws=2000, seed=42):
    """Event-clustered bootstrap of the seed-mean primary metric and of paired differences."""
    events = frame.event_key.to_numpy()
    index = [np.flatnonzero(events == e) for e in pd.unique(events)]
    label = frame.label.to_numpy()
    values = {k: [frame[m + '__prediction'].to_numpy() for m in members] for k, members in groups.items()}
    rng = np.random.default_rng(seed)
    samples = {k: [] for k in groups}
    for _ in range(draws):
        take = np.concatenate([index[i] for i in rng.integers(0, len(index), len(index))])
        if task == 'classification' and len(np.unique(label[take])) < 2:
            continue
        for key, columns in values.items():
            samples[key].append(np.mean([primary_metric(task, label[take], c[take]) for c in columns]))
    samples = {k: np.array(v) for k, v in samples.items()}
    quantiles = lambda v: np.quantile(v, [.025, .975]).tolist() if len(v) else None  # None: one class only
    interval = {k: quantiles(v) for k, v in samples.items()}
    paired = []
    for candidate, baseline in pairs:
        if candidate in samples and baseline in samples:
            diff = samples[candidate] - samples[baseline]
            paired.append(dict(candidate=candidate, baseline=baseline, metric=PRIMARY[task],
                               difference=None, interval_95=quantiles(diff),
                               draws=len(diff)))
    return interval, paired, len(index)


PAIRS = [('statistics', '{base}'), ('tfidf_qa', '{base}'), ('bert_answers', '{base}'),
         ('mean_pool', '{base}'), ('attention', '{base}'),
         ('language:mean_pool', '{base}'), ('language:attention', '{base}'),
         ('combined_tfidf_qa', 'statistics'), ('combined_bert_answers', 'statistics'),
         ('mean_pool', 'statistics'), ('attention', 'statistics'), ('attention', 'mean_pool'),
         ('language:attention', 'language:mean_pool'),
         ('tfidf_qa@forward', 'tfidf_qa@random_matched'), ('tfidf_qa@forward', 'tfidf_qa@nonforward'),
         ('bert_answers@forward', 'bert_answers@random_matched'),
         ('bert_answers@forward', 'bert_answers@nonforward'),
         ('combined_tfidf_qa@forward', 'statistics'), ('combined_bert_answers@forward', 'statistics')]


def load_task(output, task):
    """Merge test predictions of a task's completed final runs; neural columns get a run prefix."""
    lock = read_lock(output)
    merged, groups = None, {}
    for name, entry in sorted(lock.items()):
        if entry['status'] != 'completed':
            continue
        run_dir = Path(entry['output'])
        config = json.loads((run_dir / 'config.json').read_text())
        if config['task'] != task:
            continue
        if config.get('development_only', False):
            raise ValueError(f'{name} is a development run')
        frame = pd.read_csv(run_dir / 'predictions.csv')
        frame = frame[frame.split == 'test'].reset_index(drop=True)
        years = pd.read_parquet(Path(config['data']) / 'prediction_dataset.parquet', columns=['interview_id', 'year'])
        frame.insert(2, 'year', frame.interview_id.map(years.set_index('interview_id').year).astype(int))
        prefix = 'language:' if config.get('statistics_feature_set') == 'none' else ''
        rename = {}
        for key, members in model_columns(frame).items():
            new = []
            for m in members:
                label = prefix + m
                rename.update({f'{m}__{s}': f'{label}__{s}' for s in ['prediction', 'probability']})
                new.append(label)
            groups[prefix + key] = new
        frame = frame.rename(columns=rename)
        if merged is None:
            merged = frame
        else:
            if not merged.interview_id.equals(frame.interview_id):
                raise ValueError(f'{name}: test rows differ from other runs of the same task')
            columns = [c for c in frame.columns if '__' in c]
            if set(columns) & set(merged.columns):
                raise ValueError(f'{name}: model names collide with another final run')
            merged = pd.concat([merged, frame[columns]], axis=1)
    if merged is None:
        raise ValueError(f'No completed {task} runs')
    return merged, groups


def summarize_task(output, task, draws=2000):
    frame, groups = load_task(output, task)
    base = 'mean' if task == 'regression' else 'majority'
    pairs = [(a, b.format(base=base)) for a, b in PAIRS]
    populations = {'all_test': frame, f'unseen_{UNSEEN_FROM}_plus': frame[frame.year >= UNSEEN_FROM]}
    result = {}
    for population, rows in populations.items():
        rows = rows.reset_index(drop=True)
        if rows.empty:
            continue
        interval, paired, events = bootstrap(rows, task, groups, pairs, draws=draws)
        models = {}
        for key, members in groups.items():
            values = metric_values(rows, task, members)
            models[key] = {m: dict(mean=float(values[m].mean()), sd=float(values[m].std(ddof=0)))
                           for m in [PRIMARY[task]] + SECONDARY[task]}
            models[key]['seeds'] = len(members)
            models[key]['interval_95'] = interval[key]
        for p in paired:
            m = PRIMARY[task]
            p['difference'] = models[p['candidate']][m]['mean'] - models[p['baseline']][m]['mean']
        result[population] = dict(rows=len(rows), events=events, models=models, paired=paired)
    return result


def markdown(summary):
    lines = ['# Final test summary', '', f"Generated {summary['generated_at']}. Intervals: 95% event bootstrap.", '']
    for task, populations in summary['tasks'].items():
        metric = PRIMARY[task]
        for population, block in populations.items():
            lines += [f"## {task}: {population} ({block['rows']} rows, {block['events']} events)", '',
                      f'| Model | {metric} | 95% interval | ' + ' | '.join(SECONDARY[task]) + ' |',
                      '|---|---:|---:|' + '---:|' * len(SECONDARY[task])]
            for key, m in block['models'].items():
                value = f"{m[metric]['mean']:.4f}" + (f" ± {m[metric]['sd']:.4f}" if m['seeds'] > 1 else '')
                ci = '—' if m['interval_95'] is None else '[{:.4f}, {:.4f}]'.format(*m['interval_95'])
                lines.append(f'| {key} | {value} | {ci} | ' +
                             ' | '.join(f"{m[s]['mean']:.4f}" for s in SECONDARY[task]) + ' |')
            lines += ['', f'| Candidate − baseline | Δ{metric} | 95% interval |', '|---|---:|---:|']
            for p in block['paired']:
                ci = '—' if p['interval_95'] is None else '[{:+.4f}, {:+.4f}]'.format(*p['interval_95'])
                lines.append(f"| {p['candidate']} − {p['baseline']} | {p['difference']:+.4f} | {ci} |")
            lines.append('')
    return '\n'.join(lines)


def summarize(output=FINAL_OUTPUT, draws=2000):
    tasks = {}
    for task in ['regression', 'classification']:
        try:
            tasks[task] = summarize_task(output, task, draws)
        except ValueError as exc:
            if 'No completed' not in str(exc):
                raise
    if not tasks:
        raise ValueError('No completed final runs')
    summary = dict(generated_at=now(), unseen_from=UNSEEN_FROM, tasks=tasks)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2))
    (output / 'summary.md').write_text(markdown(summary))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    f = sub.add_parser('freeze')
    f.add_argument('--configs', type=Path, default=FINAL_CONFIGS)
    f.add_argument('--note', default='')
    r = sub.add_parser('run')
    r.add_argument('--configs', type=Path, default=FINAL_CONFIGS)
    r.add_argument('--output', type=Path, default=FINAL_OUTPUT)
    r.add_argument('--only', nargs='+')
    s = sub.add_parser('summarize')
    s.add_argument('--output', type=Path, default=FINAL_OUTPUT)
    s.add_argument('--draws', type=int, default=2000)
    args = parser.parse_args()
    if args.command == 'freeze':
        print(freeze(args.configs, args.note))
    elif args.command == 'run':
        print('Completed:', run(args.configs, args.output, args.only))
    else:
        summarize(args.output, args.draws)
        print((args.output / 'summary.md').read_text())


if __name__ == '__main__':
    main()
