"""Config-driven training entry point for regression, classification and attention."""
from pathlib import Path
import argparse
import json
import importlib.metadata
import numpy as np
from .dataset import prepare_task_data as prepare_data, sha256
from .features import load_embeddings, build_features, split_model_name
from .linear import improvement_labels, fit_model
from .evaluate import write_run
from .screening import freeze_screening, record_screening
from .years import selected_years, year_slug, record_year_selection


SHUFFLE_SCOPES = ('none', 'training', 'event_round')


def shuffle_training_language(text, embeddings, train, seed=42):
    """Negative control: break training language/label pairing, preserve evaluation rows."""
    order = np.arange(len(text))
    order[train] = np.random.default_rng(seed).permutation(order[train])
    return (text.iloc[order].reset_index(drop=True),
            {name: values[order] for name, values in embeddings.items()})


def event_round_order(data, seed=42):
    """Proposal experiment 7: give each row another player's interview from the same event round.

    Rows are grouped by (event_key, current_round); round 0 is the pre-tournament stage.
    Groups never cross splits because splits are assigned per event. Within every group
    of two or more players, a random cyclic derangement guarantees that no row keeps its
    own interview. Singleton groups cannot be shuffled and keep their text. Labels,
    statistics and splits are untouched; only the language source changes, for training
    AND evaluation rows, so a remaining language gain cannot be player-specific.
    """
    rng = np.random.default_rng(seed)
    order = np.arange(len(data))
    groups = data.groupby(['event_key', 'current_round'], sort=True).indices
    singletons = 0
    for key in sorted(groups):
        rows = np.asarray(groups[key])
        if len(rows) < 2:
            singletons += 1
            continue
        permuted = rng.permutation(rows)
        order[permuted] = np.roll(permuted, -1)
    summary = dict(scope='event_round', seed=seed, groups=len(groups),
                   singleton_groups=singletons,
                   rows_reassigned=int((order != np.arange(len(data))).sum()),
                   rows=len(data))
    return order, summary


def shuffle_settings(config):
    """Resolve legacy shuffle_training_text and the newer shuffle_scope key."""
    scope = config.get('shuffle_scope')
    legacy = config.get('shuffle_training_text', False)
    if scope is None:
        scope = 'training' if legacy else 'none'
    elif legacy and scope != 'training':
        raise ValueError('shuffle_training_text conflicts with shuffle_scope')
    if scope not in SHUFFLE_SCOPES:
        raise ValueError(f'shuffle_scope must be one of {SHUFFLE_SCOPES}')
    return scope, int(config.get('shuffle_seed', 42))


def apply_language_shuffle(config, data, text, embeddings, train):
    """Returns shuffled text/embeddings plus an auditable summary (None when unshuffled)."""
    scope, seed = shuffle_settings(config)
    if scope == 'none':
        return text, embeddings, None
    if scope == 'training':
        text, embeddings = shuffle_training_language(text, embeddings, train, seed)
        return text, embeddings, dict(scope=scope, seed=seed, rows=len(data),
                                      rows_reassigned=int(train.sum()))
    order, summary = event_round_order(data, seed)
    return (text.iloc[order].reset_index(drop=True),
            {name: values[order] for name, values in embeddings.items()}, summary)


def segment_subsets(config, text, train):
    """Forward-looking masks for '@subset' model names; None when no subset is requested."""
    subsets = sorted({split_model_name(name)[1] for name in config['models']} - {None})
    if not subsets:
        return None, None
    from .forward import load_lexicon, tag_interviews, subset_masks, coverage, DEFAULT_LEXICON
    lexicon = load_lexicon(config.get('forward_lexicon', DEFAULT_LEXICON))
    tags = tag_interviews(text, lexicon)
    seed = int(config.get('subset_seed', 42))
    masks = {subset: subset_masks(tags, subset, seed) for subset in subsets}
    summary = dict(lexicon=lexicon['version'], lexicon_path=lexicon['path'], lexicon_sha256=lexicon['sha256'],
                   subset_seed=seed, training_coverage=coverage(tags, masks, train))
    print(f"Segment subsets {subsets} using {lexicon['version']}", flush=True)
    return masks, summary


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
            if any(split_model_name(name)[1] and 'bert_' + representation in name for name in names):
                from .forward import segment_vector_rows
                embeddings[representation + '_segments'] = segment_vector_rows(cache, keep)
    # Shuffle controls move text and segment vectors together; tags are computed afterwards.
    text, embeddings, shuffle = apply_language_shuffle(config, data, text, embeddings, train)
    if shuffle:
        print(f'Language shuffle: {shuffle}', flush=True)
    segment_masks, segments = segment_subsets(config, text, train)
    features, transforms = build_features(data, text, train, names, embeddings,
        statistics_feature_set=config.get('statistics_feature_set', 'current'),
        segment_masks=segment_masks)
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
    metadata = dict(config=config, thresholds=thresholds, tuning=tuning, language_shuffle=shuffle,
                    segment_subsets=segments,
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
    parser.add_argument('--statistics-feature-set', choices=['current', 'history', 'current_history', 'none'],
                        help='Select current-event statistics, prior history, both, or none (neural language-only)')
    parser.add_argument('--representation', choices=['answers', 'qa'],
                        help='Text representation for attention and fine-tuning recipes')
    parser.add_argument('--tournament-filter', choices=['all', 'screened'],
                        help='Use all eligible snapshot events or remove events flagged by the scheduling screen')
    parser.add_argument('--tournament-exclusions', help='CSV with event_key,event_id,year,tournament,exclude')
    parser.add_argument('--shuffle-scope', choices=list(SHUFFLE_SCOPES),
                        help='Language control: none, training-only shuffle, or swap interviews among '
                             'players in the same event round (train and validation)')
    parser.add_argument('--shuffle-seed', type=int, help='Seed for the language shuffle (default 42)')
    parser.add_argument('--device', help='Neural models: auto (default), cpu, cuda, or cuda:N')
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
                'statistics_feature_set', 'representation', 'shuffle_scope', 'shuffle_seed', 'device']:
        if getattr(args, key, None) is not None:
            config[key] = getattr(args, key)
    if args.representation is not None and config.get('kind') not in ('attention', 'finetune'):
        raise ValueError('--representation applies only to attention and fine-tuning recipes; '
                         'linear recipes specify their models')
    if args.shuffle_scope is not None and config.get('shuffle_training_text'):
        # The CLI scope replaces a legacy recipe's training-only shuffle flag.
        config.pop('shuffle_training_text')
    if args.shuffle_seed is not None and shuffle_settings(config)[0] == 'none':
        raise ValueError('--shuffle-seed requires a shuffle scope')
    if not args.output and config.get('output_template'):
        if years is None:
            raise ValueError('An output template requires explicit prediction years')
        config['output'] = config['output_template'].format(
            years=year_slug(years), statistics_feature_set=config.get('statistics_feature_set', 'current'),
            tournament_filter=config.get('tournament_filter', 'all'),
            representation=config.get('representation', 'answers'))
        scope, seed = shuffle_settings(config)
        if args.shuffle_scope not in (None, 'none'):
            # Shuffled controls never share a directory with their unshuffled run.
            config['output'] += f'_shuffle_{scope}_s{seed}'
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
    if feature_set not in {'current', 'history', 'current_history', 'none'}:
        raise ValueError(f'Unknown statistics feature set: {feature_set}')
    if feature_set == 'none' and config.get('kind', 'linear') != 'attention':
        raise ValueError("statistics_feature_set 'none' applies only to neural attention/mean-pool recipes; "
                         'linear recipes list language-only models explicitly')
    config = freeze_screening(config)
    output = Path(config['output'])
    if output.exists():
        raise ValueError('Use a new run directory; existing results are never overwritten')
    # Fail for missing data/caches/lexicons before reserving a run directory.
    full, _, _, keep, _ = prepare_data(config)
    kind = config.get('kind', 'linear')
    if kind not in ('linear', 'attention', 'finetune'):
        raise ValueError(f'Unknown recipe kind: {kind}')
    if kind == 'finetune':
        from .finetune import validate_config
        validate_config(config)
    if kind == 'linear' and any(split_model_name(n)[1] for n in config['models']):
        from .forward import load_lexicon, subset_names, DEFAULT_LEXICON
        load_lexicon(config.get('forward_lexicon', DEFAULT_LEXICON))
        unknown = {split_model_name(n)[1] for n in config['models']} - set(subset_names()) - {None}
        if unknown:
            raise ValueError(f'Unknown segment subsets: {sorted(unknown)}')
    # Fine-tuning encodes raw text itself and needs no embedding cache.
    representations = ([config.get('representation', 'answers')] if kind == 'attention' else [] if kind == 'finetune'
                       else [r for r in ['answers', 'qa'] if any('bert_' + r in n for n in config['models'])])
    for representation in representations:
        load_embeddings(config['embeddings'], representation, full, config['data'])
    output.mkdir(parents=True)
    config = record_screening(config, full, output)
    config = record_year_selection(config, full, keep, output)
    config['input_hashes'] = {p.name: sha256(p) for p in Path(config['data']).glob('*') if p.is_file()}
    config['versions'] = {p: importlib.metadata.version(p) for p in ['numpy', 'pandas', 'scikit-learn']}
    (output / 'config.json').write_text(json.dumps(config, indent=2))
    if kind == 'attention':
        from .training import train_attention
        train_attention(config, output)
    elif kind == 'finetune':
        from .finetune import train_finetune
        train_finetune(config, output)
    else:
        train_linear(config, output)


if __name__ == '__main__':
    main()
