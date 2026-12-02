"""Config-driven training entry point for regression, classification and attention."""
from pathlib import Path
import argparse
import json
import importlib.metadata
import numpy as np
from .dataset import prepare_task_data as prepare_data, sha256
from .features import load_embeddings, build_features
from .linear import improvement_labels, fit_model
from .evaluate import write_run
from .screening import freeze_screening, record_screening


def train_linear(config, output):
    config = freeze_screening(config)
    full, data, text, keep, y = prepare_data(config)
    train = data.split.eq('train').to_numpy()
    validation = data.split.eq('validation').to_numpy()
    embeddings = {}
    names = config['models']
    for representation in ['answers', 'qa']:
        if any('bert_' + representation in name for name in names):
            cache, _ = load_embeddings(config['embeddings'], representation, full, config['data'])
            embeddings[representation] = cache['mean_vectors'][keep]
    features, transforms = build_features(data, text, train, names, embeddings,
        statistics_feature_set=config.get('statistics_feature_set', 'current'))
    pred = data[['interview_id', 'event_key', 'stage', 'split']].copy()
    pred['label'] = y
    models, thresholds, tuning = {}, {}, {}
    if config['task'] == 'regression':
        pred['mean__prediction'] = float(y[train].mean())
        pred['median__prediction'] = float(np.median(y[train]))
    else:
        rate = float(y[train].mean())
        pred['majority__probability'] = rate
        pred['majority__prediction'] = int(rate >= .5)
        thresholds['majority'] = .5
    for name, x in features.items():
        model, threshold, trials = fit_model(config['task'], x, y, train, validation, config)
        models[name], tuning[name] = model, trials
        if config['task'] == 'regression':
            pred[name + '__prediction'] = model.predict(x)
        else:
            probability = model.predict_proba(x)[:, 1]
            pred[name + '__probability'] = probability
            pred[name + '__prediction'] = (probability >= threshold).astype(int)
            thresholds[name] = threshold
        print(f'Fitted {name}', flush=True)
    metadata = dict(config=config, thresholds=thresholds, tuning=tuning,
                    class_balance={s: dict(n=int((data.split == s).sum()), improved=int(y[data.split == s].sum()))
                                   for s in ['train', 'validation', 'test'] if s in set(data.split)}
                                 if config['task'] == 'classification' else None)
    write_run(output, pred, config['task'], metadata, dict(models=models, transforms=transforms))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', help='Override the configured output directory')
    parser.add_argument('--data', help='Override the frozen snapshot directory')
    parser.add_argument('--embeddings', help='Override the embedding directory')
    parser.add_argument('--tournament-filter', choices=['all', 'screened'],
                        help='Use all eligible snapshot events or remove events flagged by the scheduling screen')
    parser.add_argument('--tournament-exclusions', help='CSV with event_key,event_id,year,tournament,exclude')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    for key in ['output', 'data', 'embeddings', 'tournament_filter', 'tournament_exclusions']:
        if getattr(args, key):
            config[key] = getattr(args, key)
    if config['task'] not in ['regression', 'classification']:
        raise ValueError('task must be regression or classification')
    feature_set = config.get('statistics_feature_set', 'current')
    if feature_set not in {'current', 'history', 'current_history'}:
        raise ValueError(f'Unknown statistics feature set: {feature_set}')
    if config.get('kind', 'linear') != 'linear' and (config.get('development_only', False) or feature_set != 'current'):
        raise ValueError('Historical feature sets and development_only currently support linear models only')
    config = freeze_screening(config)
    output = Path(config['output'])
    if output.exists():
        raise ValueError('Use a new run directory; existing results are never overwritten')
    # Fail for missing data/caches before reserving a run directory.
    full, _, _, _, _ = prepare_data(config)
    representations = ([config.get('representation', 'answers')] if config.get('kind') == 'attention' else
                       [r for r in ['answers', 'qa'] if any('bert_' + r in n for n in config['models'])])
    for representation in representations:
        load_embeddings(config['embeddings'], representation, full, config['data'])
    output.mkdir(parents=True)
    config = record_screening(config, full, output)
    config['input_hashes'] = {p.name: sha256(p) for p in Path(config['data']).glob('*') if p.is_file()}
    config['versions'] = {p: importlib.metadata.version(p) for p in ['numpy', 'pandas', 'scikit-learn']}
    (output / 'config.json').write_text(json.dumps(config, indent=2))
    if config.get('kind', 'linear') == 'attention':
        from .training import train_attention
        train_attention(config, output)
    else:
        train_linear(config, output)


if __name__ == '__main__':
    main()
