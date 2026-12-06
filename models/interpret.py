"""Validation-only interpretability: attention weights by forward-looking category, residual
breakdowns with the largest errors, and top TF-IDF coefficients (proposal: qualitative error
analysis and attention weights alongside language ablations).

Every command reads an existing development run and never touches test rows.
"""
from pathlib import Path
import argparse
import json
import pickle

import numpy as np
import pandas as pd

from .dataset import prepare_task_data as prepare_data
from .forward import CATEGORIES, DEFAULT_LEXICON, load_lexicon, tag_interviews, usable_segments


def load_run(run):
    run = Path(run)
    config = json.loads((run / 'config.json').read_text())
    if not config.get('development_only', False):
        raise ValueError('Interpret development-only runs; test outputs must not be inspected here')
    metadata = json.loads((run / 'metadata.json').read_text())
    with (run / 'models.pkl').open('rb') as stream:
        fitted = pickle.load(stream)
    return config, metadata, fitted


def excerpt(text, limit=220):
    text = ' '.join(str(text).split())
    return text if len(text) <= limit else text[:limit - 1] + '…'


def attention_weights(run, lexicon_path=DEFAULT_LEXICON, device='cpu'):
    """Per-segment learned attention for validation interviews, tagged with forward categories."""
    import torch
    from .attention import InterviewModel
    from .features import load_embeddings
    config, metadata, fitted = load_run(run)
    if config.get('kind') != 'attention':
        raise ValueError('Attention weights need a neural attention run')
    full, data, text, keep, y = prepare_data(config)
    cache, _ = load_embeddings(config['embeddings'], config.get('representation', 'answers'), full, config['data'])
    validation = np.flatnonzero(data.split.eq('validation').to_numpy())
    selected = np.flatnonzero(keep)
    transform = fitted['transform']
    stats = (np.zeros((len(data), 0), np.float32) if transform is None
             else transform.transform(data).astype(np.float32))
    lexicon = load_lexicon(lexicon_path)
    tags = tag_interviews(text.iloc[validation].reset_index(drop=True), lexicon)
    rows = []
    for name, state in fitted['states'].items():
        if not state.get('attention'):
            continue
        model = InterviewModel(state['stats_dim'], attention=True, **state['architecture'])
        model.load_state_dict(state['state_dict'])
        model.eval()
        for position, row in enumerate(validation):
            i = selected[row]
            vectors = torch.from_numpy(cache['vectors'][cache['offsets'][i]:cache['offsets'][i + 1]]).unsqueeze(0)
            padding = torch.zeros(1, vectors.shape[1], dtype=torch.bool)
            with torch.inference_mode():
                _, weights = model(vectors, padding, torch.from_numpy(stats[row:row + 1]), return_weights=True)
            weights = weights[0].numpy()
            segments = usable_segments(text.segments.iloc[row])
            if len(segments) != len(weights) or len(tags[position]) != len(weights):
                raise ValueError('Cached segments do not align with interview text')
            for index, (weight, segment, categories) in enumerate(zip(weights, segments, tags[position])):
                rows.append(dict(model=name, interview_id=data.interview_id.iloc[row], stage=data.stage.iloc[row],
                                 segment_index=index, segments=len(weights), weight=float(weight),
                                 relative_weight=float(weight * len(weights)), forward=bool(categories),
                                 **{c: c in categories for c in CATEGORIES},
                                 question=excerpt(segment.get('question', ''), 120),
                                 answer=excerpt(segment['answer'])))
    if not rows:
        raise ValueError('Run contains no attention models')
    frame = pd.DataFrame(rows)
    # relative_weight = weight × segment count: 1.0 equals uniform mean pooling.
    groups = {'all': frame, 'forward': frame[frame.forward], 'nonforward': frame[~frame.forward]}
    groups.update({c: frame[frame[c]] for c in CATEGORIES})
    summary = pd.DataFrame([dict(group=g, segments=len(f), mean_relative_weight=f.relative_weight.mean(),
                                 sd_across_models=f.groupby('model').relative_weight.mean().std(ddof=0))
                            for g, f in groups.items()])
    return frame, summary, dict(lexicon=lexicon['version'], lexicon_sha256=lexicon['sha256'])


def residuals(run, model, top=15):
    """Validation residual breakdowns and the largest absolute errors for one model column."""
    config, metadata, _ = load_run(run)
    if metadata['task'] != 'regression':
        raise ValueError('Residual analysis applies to regression runs')
    predictions = pd.read_csv(Path(run) / 'predictions.csv')
    column = f'{model}__prediction'
    if column not in predictions:
        raise ValueError(f'Unknown model {model}; available: '
                         + ', '.join(c.removesuffix('__prediction') for c in predictions if c.endswith('__prediction')))
    full, data, text, _, _ = prepare_data(config)
    frame = data.merge(predictions[['interview_id', 'label', column]], on='interview_id', validate='one_to_one')
    frame = frame.loc[frame.split.eq('validation')].copy()
    frame['residual'] = frame[column] - frame['label']
    frame['abs_error'] = frame.residual.abs()
    frame['history_band'] = pd.cut(frame.history_n_rounds, [-1, 0, 49, 199, np.inf],
                                   labels=['none', '1–49', '50–199', '200+'])
    frame['current_band'] = pd.cut(frame.current_relative, [-np.inf, -4, -1, 1, np.inf],
                                   labels=['≤ −4', '−4 to −1', '−1 to 1', '> 1']).cat.add_categories('pre').fillna('pre')

    def table(by):
        return (frame.groupby(by, observed=True)
                .agg(n=('residual', 'size'), MAE=('abs_error', 'mean'), mean_residual=('residual', 'mean'))
                .reset_index())
    breakdowns = {name: table(name) for name in ['stage', 'current_round', 'history_band', 'current_band']}
    words = text.set_index('interview_id').segments
    worst = frame.nlargest(top, 'abs_error')[['interview_id', 'stage', 'current_round', 'current_relative',
                                              'label', column, 'residual']].copy()
    worst['answers_excerpt'] = [excerpt(' '.join(s['answer'] for s in usable_segments(words[i])), 300)
                                for i in worst.interview_id]
    return breakdowns, worst


def coefficients(run, model, top=25):
    """Largest positive/negative TF-IDF weights of a fitted linear text model."""
    _, metadata, fitted = load_run(run)
    estimator = fitted['models'][model]
    base = model.removeprefix('combined_')
    if not base.startswith('tfidf_'):
        raise ValueError('Coefficient listing supports tfidf_* and combined_tfidf_* models')
    names = list(fitted['transforms'][base].get_feature_names_out())
    weights = np.ravel(estimator.coef_)
    offset = len(weights) - len(names)
    if offset and not model.startswith('combined_'):
        raise ValueError('Unexpected coefficient count')
    frame = pd.DataFrame(dict(term=names, coefficient=weights[offset:]))
    direction = 'worse next round (higher score)' if metadata['task'] == 'regression' else 'more likely to improve'
    return (frame.nlargest(top, 'coefficient'), frame.nsmallest(top, 'coefficient'), direction)


def markdown(frame, digits=4):
    columns = list(frame.columns)
    lines = ['| ' + ' | '.join(columns) + ' |', '|' + '---|' * len(columns)]
    for row in frame.itertuples(index=False):
        lines.append('| ' + ' | '.join(f'{v:.{digits}f}' if isinstance(v, float) else str(v).replace('|', '/')
                                       for v in row) + ' |')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    weights = commands.add_parser('weights', help='Attention weights by forward-looking category')
    weights.add_argument('run')
    weights.add_argument('--lexicon', default=DEFAULT_LEXICON)
    error = commands.add_parser('residuals', help='Validation residual breakdowns and largest errors')
    error.add_argument('run')
    error.add_argument('--model', required=True)
    error.add_argument('--top', type=int, default=15)
    terms = commands.add_parser('coefficients', help='Top TF-IDF coefficients of a linear run')
    terms.add_argument('run')
    terms.add_argument('--model', default='tfidf_qa')
    terms.add_argument('--top', type=int, default=25)
    for command in (weights, error, terms):
        command.add_argument('--output', required=True, help='New directory for tables and summary.md')
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    lines = [f'# Interpretability: {args.command}', '', f'Run: `{args.run}`. Validation rows only.', '']
    if args.command == 'weights':
        frame, summary, lexicon = attention_weights(args.run, args.lexicon)
        frame.to_csv(output / 'segment_weights.csv', index=False)
        summary.to_csv(output / 'weight_summary.csv', index=False)
        lines += [f"Lexicon {lexicon['lexicon']} (sha256 {lexicon['lexicon_sha256'][:12]}). Relative weight = "
                  'attention weight × segment count; 1.0 equals uniform mean pooling. '
                  'SD is across seeds/models.', '', markdown(summary)]
    elif args.command == 'residuals':
        breakdowns, worst = residuals(args.run, args.model, args.top)
        for name, table in breakdowns.items():
            table.to_csv(output / f'by_{name}.csv', index=False)
            lines += [f'## By {name}', '', markdown(table), '']
        worst.to_csv(output / 'largest_errors.csv', index=False)
        lines += ['## Largest absolute errors', '', markdown(worst, 2)]
    else:
        positive, negative, direction = coefficients(args.run, args.model, args.top)
        positive.to_csv(output / 'positive.csv', index=False)
        negative.to_csv(output / 'negative.csv', index=False)
        lines += [f'Positive coefficients point toward: {direction}.', '', '## Most positive', '',
                  markdown(positive), '', '## Most negative', '', markdown(negative)]
    (output / 'summary.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
