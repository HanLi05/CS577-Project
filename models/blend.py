"""Blend independently trained models using validation data only."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score, mean_absolute_error
from .evaluate import evaluate_predictions
from .linear import THRESHOLDS


def choose_blend(y, statistics, text, task):
    best, trials = None, []
    for weight in np.linspace(0., 1., 21):
        prediction = (1 - weight) * np.asarray(statistics) + weight * np.asarray(text)
        if task == 'regression':
            error = float(mean_absolute_error(y, prediction))
            rank = (-error, -float(weight))
            trials.append(dict(text_weight=float(weight), validation_MAE=error))
            if best is None or rank > best[0]:
                best = (rank, float(weight), None)
        else:
            auc = float(roc_auc_score(y, prediction))
            for threshold in THRESHOLDS:
                score = float(f1_score(y, prediction >= threshold, labels=[0, 1], average='macro', zero_division=0))
                rank = (score, auc, -float(weight), -abs(float(threshold) - .5))
                trials.append(dict(text_weight=float(weight), threshold=float(threshold),
                                   validation_macro_F1=score, validation_ROC_AUC=auc))
                if best is None or rank > best[0]:
                    best = (rank, float(weight), float(threshold))
    return best[1], best[2], trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--statistics-run', required=True)
    parser.add_argument('--text-run', required=True)
    parser.add_argument('--statistics-model', default='statistics')
    parser.add_argument('--text-model', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise ValueError('Use a new output directory')
    left_meta = json.loads((Path(args.statistics_run) / 'metadata.json').read_text())
    right_meta = json.loads((Path(args.text_run) / 'metadata.json').read_text())
    if left_meta['task'] != right_meta['task']:
        raise ValueError('Cannot blend different tasks')
    task = left_meta['task']
    left = pd.read_csv(Path(args.statistics_run) / 'predictions.csv').set_index('interview_id')
    right = pd.read_csv(Path(args.text_run) / 'predictions.csv').set_index('interview_id')
    if not left.index.is_unique or not right.index.is_unique or set(left.index) != set(right.index):
        raise ValueError('Both models must predict the same unique interview IDs')
    right = right.loc[left.index]
    if not left[['event_key', 'stage', 'split', 'label']].equals(right[['event_key', 'stage', 'split', 'label']]):
        raise ValueError('Model labels/splits do not match')
    suffix = '__probability' if task == 'classification' else '__prediction'
    statistics = left[args.statistics_model + suffix]
    text = right[args.text_model + suffix]
    validation = left.split.eq('validation')
    weight, threshold, trials = choose_blend(left.loc[validation, 'label'], statistics[validation],
                                            text[validation], task)
    predictions = left[['event_key', 'stage', 'split', 'label']].reset_index()
    blended = (1 - weight) * statistics.to_numpy() + weight * text.to_numpy()
    thresholds = {}
    if task == 'classification':
        predictions['blend__probability'] = blended
        predictions['blend__prediction'] = (blended >= threshold).astype(int)
        thresholds['blend'] = threshold
    else:
        predictions['blend__prediction'] = blended
    output.mkdir(parents=True)
    metadata = dict(task=task, text_weight=weight, thresholds=thresholds, trials=trials,
                    inputs=vars(args), metrics=evaluate_predictions(predictions, task, thresholds))
    predictions.to_csv(output / 'predictions.csv', index=False)
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata['metrics'], indent=2))


if __name__ == '__main__':
    main()
