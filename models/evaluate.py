"""Shared metrics and standalone evaluation of a saved predictions CSV."""
import argparse
import pickle
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
    roc_auc_score, average_precision_score, precision_score, recall_score,
    confusion_matrix, log_loss, brier_score_loss, mean_absolute_error, mean_squared_error)


def regression_metrics(y, prediction):
    return dict(MAE=float(mean_absolute_error(y, prediction)),
                RMSE=float(np.sqrt(mean_squared_error(y, prediction))), n=len(y))


def classification_metrics(y, probability, threshold=.5, prediction=None):
    y = np.asarray(y)
    probability = np.asarray(probability)
    predicted = probability >= threshold if prediction is None else np.asarray(prediction)
    both_classes = len(np.unique(y)) == 2
    return dict(accuracy=float(accuracy_score(y, predicted)),
                balanced_accuracy=float(balanced_accuracy_score(y, predicted)),
                macro_F1=float(f1_score(y, predicted, labels=[0, 1], average='macro', zero_division=0)),
                ROC_AUC=float(roc_auc_score(y, probability)) if both_classes else None,
                average_precision=float(average_precision_score(y, probability)) if y.sum() else None,
                improved_precision=float(precision_score(y, predicted, zero_division=0)),
                improved_recall=float(recall_score(y, predicted, zero_division=0)),
                confusion_matrix=confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
                log_loss=float(log_loss(y, probability, labels=[0, 1])),
                brier_score=float(brier_score_loss(y, probability)), n=len(y), threshold=float(threshold))


def evaluate_predictions(predictions, task, thresholds=None):
    names = [c.removesuffix('__prediction') for c in predictions if c.endswith('__prediction')]
    results = {}
    for name in names:
        results[name] = {}
        for split in ['train', 'validation', 'test']:
            if split not in set(predictions.split):
                continue
            results[name][split] = {}
            for stage in ['all', 'pre', 'post']:
                rows = predictions[(predictions.split == split) &
                                   ((predictions.stage == stage) if stage != 'all' else True)]
                if rows.empty:
                    continue
                if task == 'regression':
                    value = regression_metrics(rows.label, rows[name + '__prediction'])
                else:
                    value = classification_metrics(rows.label, rows[name + '__probability'],
                                                   (thresholds or {}).get(name, .5),
                                                   rows[name + '__prediction'])
                results[name][split][stage] = value
    return results




def event_bootstrap(predictions, task, candidate, baseline, metric, draws=2000, seed=42):
    """Paired test-event resampling with fixed predictions and thresholds.

    Positive differences favor candidate: baseline-candidate for MAE/RMSE,
    candidate-baseline for classification metrics. This is conditional on the
    fitted models and does not correct repeated test use or model selection.
    """
    frame = predictions[predictions.split == 'test'].reset_index(drop=True)
    if frame.empty:
        raise ValueError('No test rows')
    groups = [np.flatnonzero(frame.event_key.to_numpy() == e) for e in frame.event_key.unique()]
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(draws):
        take = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        rows = frame.iloc[take]
        if task == 'classification' and len(rows.label.unique()) < 2:
            continue
        values = {}
        for name in [candidate, baseline]:
            if task == 'regression':
                values[name] = regression_metrics(rows.label, rows[name + '__prediction'])[metric]
            else:
                values[name] = classification_metrics(rows.label, rows[name + '__probability'],
                    prediction=rows[name + '__prediction'])[metric]
        difference = values[candidate] - values[baseline]
        differences.append(-difference if task == 'regression' else difference)
    if not differences:
        raise ValueError('No bootstrap samples had evaluable classes')
    return dict(metric=metric, candidate=candidate, baseline=baseline,
                interval_95=np.quantile(differences, [.025, .975]).tolist(),
                events=len(groups), draws=len(differences), positive_favors_candidate=True)

def write_run(output, predictions, task, metadata, fitted):
    from .screening import verify_run_screening
    from .years import verify_year_selection
    config = metadata.get('config', {})
    development = metadata.get('config', {}).get('development_only', False)
    if development and predictions.split.eq('test').any():
        raise ValueError('Development run must not contain test predictions or labels')
    verify_run_screening(config, output)
    verify_year_selection(config, output)
    report_split = 'test' if 'test' in set(predictions.split) else 'validation'
    thresholds = metadata.get('thresholds', {})
    metrics = evaluate_predictions(predictions, task, thresholds)
    metadata.update(task=task, metrics=metrics)
    if metadata.get('runs'):
        summaries = {}
        for family in sorted({name.rsplit('_', 1)[0] for name in metadata['runs']}):
            members = [name for name in metadata['runs'] if name.rsplit('_', 1)[0] == family]
            reported = [metrics[name][report_split]['all'] for name in members]
            selected = ['MAE', 'RMSE'] if task == 'regression' else ['accuracy', 'balanced_accuracy', 'macro_F1', 'ROC_AUC']
            summaries[family] = {key: dict(mean=float(np.mean([v[key] for v in reported])),
                                           std=float(np.std([v[key] for v in reported]))) for key in selected}
        metadata['seed_summary'] = summaries
    predictions.to_csv(output / 'predictions.csv', index=False)
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    with (output / 'models.pkl').open('wb') as stream:
        pickle.dump(fitted, stream)
    lines = ['# Model run', '', f'Task: {task}. Outcomes and splits are specified in config.json.', '',
             f'| Model | {report_split.capitalize()} metrics |', '|---|---|']
    for name, splits in metrics.items():
        value = splits.get(report_split, {}).get('all', {})
        lines.append(f'| {name} | ' + ', '.join(f'{k}: {v:.4f}' for k, v in value.items()
                                              if k in ['MAE', 'RMSE', 'accuracy', 'balanced_accuracy', 'macro_F1', 'ROC_AUC'] and v is not None) + ' |')
    lines += ['', 'Settings were selected on validation data; no refit or test-based model selection. Known timing assumptions and repeated test use remain limitations. Classification accuracy alone is not evidence of added text information.']
    if development:
        lines += ['', 'Development-only run: test rows were excluded before feature fitting, predictions and label export. Validation metrics reflect hyperparameter selection; they are not an independent final evaluation.']
    lines += ['', f"Tournament filter: {config.get('tournament_filter', 'all')}."]
    segments = metadata.get('segment_subsets')
    if segments:
        cover = segments['training_coverage']
        lines += ['', f"**Segment subsets ({segments['lexicon']}, sha256 {segments['lexicon_sha256'][:12]}):** "
                  "models named `name@subset` use only the retained usable segments; empty subsets are kept "
                  "with a `subset_empty` indicator. Training coverage: "
                  f"{cover['segments']} segments in {cover['interviews']} interviews; " +
                  '; '.join(f"{name} keeps {v['segments_kept']} segments, {v['empty_interviews']} empty interviews"
                            for name, v in cover['subsets'].items()) + '.']
    shuffle = metadata.get('language_shuffle')
    if shuffle:
        lines += ['', f"**Language shuffle control ({shuffle['scope']}, seed {shuffle['seed']}):** "
                  f"{shuffle['rows_reassigned']}/{shuffle['rows']} rows received another interview's text. "
                  'Statistics-only models are unaffected; compare language models with the matching unshuffled run.']
        if shuffle['scope'] == 'event_round':
            lines[-1] += (f" Text was exchanged only among players in the same event and completed round "
                          f"({shuffle['groups']} groups, {shuffle['singleton_groups']} singletons kept their own text), "
                          'for training and validation rows alike.')
    if config.get('year_selection'):
        selection = config['year_selection']
        lines += ['', 'Prediction years: ' + ', '.join(map(str, selection['years'])) + '.',
                  f"After year, screening, task, and split restrictions: {selection['examples_retained']} examples "
                  f"from {selection['events_retained']} events. See year_selection.csv. "
                  'Saved event splits and prior scoring history are unchanged.']
    if config.get('tournament_screening'):
        screen = config['tournament_screening']
        lines += ['', f"Retained {screen['events_retained']}/{screen['events_before']} eligible snapshot events "
                  f"and {screen['examples_retained']}/{screen['examples_before']} examples before year/task/development restrictions. "
                  'See tournament_screening.csv for the event audit. Original splits and historical features are preserved.']
    if config.get('tournament_exclusions'):
        lines += ['', 'The supplied AI-assisted screen is a heuristic: no means no confirmed scheduling exception identified, '
                  'not independently verified interview timing. The exact policy and its hash are recorded in this run.']
    if metadata.get('seed_summary'):
        lines += ['', f'## All-seed {report_split} summary', '', 'Population standard deviation across seeds; not an event confidence interval.', '']
        for family, values in metadata['seed_summary'].items():
            lines.append(f"{family}: " + ', '.join(f"{key} {value['mean']:.4f} ± {value['std']:.4f}" for key, value in values.items()))
    (output / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({n: s.get(report_split, {}).get('all') for n, s in metrics.items()}, indent=2))



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', help='Run directory containing predictions.csv and metadata.json')
    parser.add_argument('--compare-models', nargs=2, metavar=('CANDIDATE', 'BASELINE'))
    parser.add_argument('--metric', default=None)
    args = parser.parse_args()
    run = Path(args.run)
    metadata = json.loads((run / 'metadata.json').read_text())
    result = evaluate_predictions(pd.read_csv(run / 'predictions.csv'), metadata['task'],
                                  metadata.get('thresholds'))
    if args.compare_models:
        result['paired_event_bootstrap'] = event_bootstrap(pd.read_csv(run / 'predictions.csv'), metadata['task'], *args.compare_models, args.metric or ('MAE' if metadata['task'] == 'regression' else 'macro_F1'))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
