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
from .years import selected_years, year_slug, record_year_selection


def shuffle_training_language(text, embeddings, train, seed=42):
    """Negative control: break training language/label pairing, preserve evaluation rows."""
    order = np.arange(len(text))
    order[train] = np.random.default_rng(seed).permutation(order[train])
    return (text.iloc[order].reset_index(drop=True),
            {name: values[order] for name, values in embeddings.items()})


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
    if config.get('shuffle_training_text', False):
        text, embeddings = shuffle_training_language(text, embeddings, train,
                                                     config.get('shuffle_seed', 42))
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


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', help='Override the configured output directory')
    parser.add_argument('--data', help='Override the frozen snapshot directory')
    parser.add_argument('--embeddings', help='Override the embedding directory')
    parser.add_argument('--years', nargs='+', type=int, metavar='YEAR',
                        help='Select any prediction years, e.g. 2015 2018 2022 2025; cannot combine with a range')
    parser.add_argument('--start-year', type=int, help='First prediction year of an inclusive range (default 2015)')
    parser.add_argument('--end-year', type=int, help='Last prediction year of an inclusive range (default 2025)')
    parser.add_argument('--statistics-feature-set', choices=['current', 'history', 'current_history'],
                        help='Select current-event statistics, prior history, or both')
    parser.add_argument('--representation', choices=['answers', 'qa'],
                        help='Text representation for attention recipes')
    parser.add_argument('--tournament-filter', choices=['all', 'screened'],
                        help='Use all eligible snapshot events or remove events flagged by the scheduling screen')
    parser.add_argument('--tournament-exclusions', help='CSV with event_key,event_id,year,tournament,exclude')
    return parser


def resolve_config(config, args):
    """CLI year selections replace configured selections; legacy paths stay explicit."""
    config = dict(config)
    if args.years is not None and (args.start_year is not None or args.end_year is not None):
        raise ValueError('Use --years OR --start-year/--end-year, not both')
    if any(getattr(args, key) is not None for key in ['years', 'start_year', 'end_year']):
        for key in ['years', 'start_year', 'end_year']:
            config.pop(key, None)
            if getattr(args, key) is not None:
                config[key] = getattr(args, key)
    years = selected_years(config)
    if years is not None:
        config.pop('start_year', None)
        config.pop('end_year', None)
        config['years'] = years
    for key in ['output', 'data', 'embeddings', 'tournament_filter', 'tournament_exclusions',
                'statistics_feature_set', 'representation']:
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    if args.representation is not None and config.get('kind') != 'attention':
        raise ValueError('--representation applies only to attention recipes; linear recipes specify their models')
    if not args.output and config.get('output_template'):
        if years is None:
            raise ValueError('An output template requires explicit prediction years')
        config['output'] = config['output_template'].format(
            years=year_slug(years), statistics_feature_set=config.get('statistics_feature_set', 'current'),
            tournament_filter=config.get('tournament_filter', 'all'),
            representation=config.get('representation', 'answers'))
    return config


def main():
    parser = build_parser()
    args = parser.parse_args()
    try:
        config = resolve_config(json.loads(Path(args.config).read_text()), args)
    except ValueError as exc:
        parser.error(str(exc))
    if config['task'] not in ['regression', 'classification']:
        raise ValueError('task must be regression or classification')
    feature_set = config.get('statistics_feature_set', 'current')
    if feature_set not in {'current', 'history', 'current_history'}:
        raise ValueError(f'Unknown statistics feature set: {feature_set}')
    config = freeze_screening(config)
    output = Path(config['output'])
    if output.exists():
        raise ValueError('Use a new run directory; existing results are never overwritten')
    # Fail for missing data/caches before reserving a run directory.
    full, _, _, keep, _ = prepare_data(config)
    representations = ([config.get('representation', 'answers')] if config.get('kind') == 'attention' else
                       [r for r in ['answers', 'qa'] if any('bert_' + r in n for n in config['models'])])
    for representation in representations:
        load_embeddings(config['embeddings'], representation, full, config['data'])
    output.mkdir(parents=True)
    config = record_screening(config, full, output)
    config = record_year_selection(config, full, keep, output)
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
