"""Paired, descriptive validation analysis; seeds and draws are repeated measures."""
from pathlib import Path
import html
import json

import numpy as np
import pandas as pd

from .evaluate import regression_metrics
from .forward import CATEGORIES


KEYS = ['interview_id', 'seed', 'model']
CONDITIONS = ('full', 'top', 'bottom', 'random', 'random_length')


def effect_rows(predictions: pd.DataFrame) -> pd.DataFrame:
    frame = predictions.copy()
    if frame.empty or not frame.split.eq('validation').all():
        raise ValueError('Ablation effects require validation rows only')
    if not frame.condition.isin(CONDITIONS).all() or not np.isfinite(frame[['label', 'prediction']]).all().all():
        raise ValueError('Invalid conditions or nonfinite predictions')
    if frame.duplicated(KEYS + ['condition', 'draw']).any():
        raise ValueError('Duplicate prediction records')
    baseline = frame[frame.condition.eq('full')]
    if baseline.duplicated(KEYS).any():
        raise ValueError('Duplicate full-interview baselines')
    identity = ['event_key', 'stage', 'split', 'label', 'eligible', 'length_informative']
    baseline = baseline[KEYS + identity + ['prediction']].rename(
        columns={column: 'full_' + column for column in identity + ['prediction']})
    frame = frame.merge(baseline, on=KEYS, how='left', validate='many_to_one')
    if frame.full_prediction.isna().any():
        raise ValueError('Missing full-interview baseline')
    for column in identity:
        if not frame[column].eq(frame['full_' + column]).all():
            raise ValueError(f'Inconsistent interview identity: {column}')
    for (_, _), group in frame.groupby(['seed', 'model']):
        expected = set(group[group.condition.eq('full')].interview_id)
        if set(group.condition) != set(CONDITIONS):
            raise ValueError('Missing ablation condition')
        for _, condition in group.groupby(['condition', 'draw']):
            if set(condition.interview_id) != expected:
                raise ValueError('Condition cohorts differ')
    frame = frame.drop(columns=['full_' + column for column in identity])
    frame['signed_change'] = frame.prediction - frame.full_prediction
    frame['absolute_change'] = frame.signed_change.abs()
    frame['full_absolute_error'] = (frame.label - frame.full_prediction).abs()
    frame['error_change'] = (frame.label - frame.prediction).abs() - frame.full_absolute_error
    return frame


def _condition_metrics(frame):
    result = {}
    for condition, rows in frame.groupby('condition', sort=True):
        by_draw = []
        for (seed, draw), draw_rows in rows.groupby(['seed', 'draw'], sort=True):
            by_draw.append(dict(seed=int(seed), draw=int(draw),
                **regression_metrics(draw_rows.label, draw_rows.prediction),
                absolute_change=float(draw_rows.absolute_change.mean()),
                error_change=float(draw_rows.error_change.mean()),
                removed_words=float(draw_rows.removed_word_count.mean())))
        per_seed = pd.DataFrame(by_draw).drop(columns=['draw', 'n']).groupby('seed').mean()
        result[condition] = dict(interviews=int(rows.interview_id.nunique()),
            seeds={str(seed): {k: float(v) for k, v in row.items()} for seed, row in per_seed.iterrows()},
            mean={k: float(v) for k, v in per_seed.mean().items()},
            std={k: float(v) for k, v in per_seed.std(ddof=0).items()})
    return result


def _contrast(frame, control, draws, seed):
    # Average random draws within seed, pair within seed, then average seeds within interview.
    columns = ['absolute_change', 'error_change']
    keys = ['event_key', 'interview_id', 'seed']
    left = frame[frame.condition.eq('top')].groupby(keys)[columns].mean()
    right = frame[frame.condition.eq(control)].groupby(keys)[columns].mean()
    if not left.index.equals(right.index):
        raise ValueError('Paired contrast has different interview/seed membership')
    differences = (left - right).groupby(['event_key', 'interview_id']).mean()
    result = {}
    for column in columns:
        values = differences[column]
        groups = values.groupby('event_key').agg(['sum', 'count'])
        interval = None
        if len(groups) >= 2:
            rng = np.random.default_rng(seed)
            take = rng.integers(len(groups), size=(draws, len(groups)))
            estimates = groups['sum'].to_numpy()[take].sum(1) / groups['count'].to_numpy()[take].sum(1)
            interval = np.quantile(estimates, [.025, .975]).tolist()
        result[column] = dict(estimate=float(values.mean()) if len(values) else None,
            interval_95=interval, interviews=len(values), events=len(groups),
            draws=draws if interval is not None else 0)
    return result


def _overlap(frame, control):
    keys = ['interview_id', 'seed']
    target = frame[frame.condition.eq('top')].groupby(keys).removed_index.first()
    bottom = frame[frame.condition.eq('bottom')].groupby(keys).removed_index.first()
    rows = frame[frame.condition.eq(control)]
    idx = pd.MultiIndex.from_frame(rows[keys])
    return dict(top=float(np.mean(rows.removed_index.to_numpy() == target.reindex(idx).to_numpy())),
                bottom=float(np.mean(rows.removed_index.to_numpy() == bottom.reindex(idx).to_numpy())))


def summarize(effects: pd.DataFrame, bootstrap_draws: int = 2000, seed: int = 42) -> dict:
    if bootstrap_draws < 1:
        raise ValueError('Bootstrap draw count must be positive')
    baseline = effects[effects.condition.eq('full')]
    unique = baseline.drop_duplicates('interview_id')
    summary = dict(coverage=dict(interviews=len(unique), events=int(unique.event_key.nunique()),
        eligible_interviews=int(unique.eligible.sum()), singleton_interviews=int((~unique.eligible).sum())),
        models={})
    for name, all_rows in effects.groupby('model', sort=True):
        rows = all_rows[all_rows.eligible]
        # Fixed intersection across checkpoint seeds for this separate sensitivity cohort.
        informative = rows.groupby('interview_id').length_informative.all()
        length = rows[rows.interview_id.isin(informative[informative].index)]
        summary['models'][name] = dict(
            full_cohort=_condition_metrics(all_rows[all_rows.condition.eq('full')]),
            conditions=_condition_metrics(rows[rows.condition.ne('random_length')]),
            contrasts={'top_minus_random': _contrast(rows, 'random', bootstrap_draws, seed)},
            overlap=_overlap(rows, 'random') if not rows.empty else None,
            length_sensitivity=dict(interviews=int(length.interview_id.nunique()),
                conditions=_condition_metrics(length[length.condition.isin(['full', 'top', 'random_length'])]),
                contrasts={'top_minus_random_length': _contrast(length, 'random_length', bootstrap_draws, seed)},
                overlap=_overlap(length, 'random_length') if not length.empty else None),
            stages={stage: _condition_metrics(part[part.condition.ne('random_length')])
                    for stage, part in rows.groupby('stage', sort=True)})
    return summary


def select_cases(effects: pd.DataFrame, per_bucket: int = 3, seed: int = 42) -> pd.DataFrame:
    frame = effects[effects.model.eq('attention') & effects.seed.eq(42) &
                    effects.condition.eq('top') & effects.eligible].drop_duplicates('interview_id')
    frame = frame.sort_values('interview_id')
    remaining = frame.copy()
    selected, shortages = [], {}
    for bucket, column, ascending, sign in [
            ('largest_error', 'full_absolute_error', False, None),
            ('helpful_top', 'error_change', False, 1),
            ('harmful_top', 'error_change', True, -1),
            ('random', None, True, None)]:
        candidates = remaining
        if sign is not None:
            candidates = candidates[candidates.error_change * sign > 0]
        if column:
            candidates = candidates.sort_values([column, 'interview_id'], ascending=[ascending, True])
        elif len(candidates):
            candidates = candidates.iloc[np.random.default_rng(seed).permutation(len(candidates))]
        chosen = candidates.head(per_bucket)
        selected.extend(dict(interview_id=iid, bucket=bucket, rank=i+1)
                        for i, iid in enumerate(chosen.interview_id))
        shortages[bucket] = per_bucket - len(chosen)
        remaining = remaining[~remaining.interview_id.isin(chosen.interview_id)]
    result = pd.DataFrame(selected, columns=['interview_id', 'bucket', 'rank'])
    result.attrs['shortages'] = shortages
    return result


def _metric_table(conditions):
    lines = ['| Condition | Interviews | MAE (seed mean ± SD) | RMSE | Absolute change | Error change | Words removed |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for condition, values in conditions.items():
        mean, std = values['mean'], values['std']
        lines.append(f"| {condition} | {values['interviews']} | {mean['MAE']:.6f} ± {std['MAE']:.6f} | "
                     f"{mean['RMSE']:.6f} | {mean['absolute_change']:.6f} | {mean['error_change']:+.6f} | "
                     f"{mean['removed_words']:.1f} |")
    return lines


def write_report(output: Path, segments: pd.DataFrame, effects: pd.DataFrame, summary: dict,
                 cases: pd.DataFrame, case_deletions: pd.DataFrame) -> None:
    output = Path(output)
    coverage = summary['coverage']
    lines = ['# Fixed-model attention ablation', '',
        'Descriptive validation analysis of final pooling weights. Models and statistics are fixed.', '',
        f"{coverage['interviews']} interviews / {coverage['events']} events; "
        f"{coverage['eligible_interviews']} deletion-eligible, {coverage['singleton_interviews']} singleton interviews unchanged.", '',
        'Positive error change means deletion worsens prediction. Random metrics are computed per draw before averaging.', '',
        'Validation was already used for checkpoint selection. Event-bootstrap intervals are conditional on fitted models; '
        'masking changes the input distribution. These are sensitivity comparisons, not causal explanations or independent-test claims.']
    for name, values in summary['models'].items():
        lines += ['', f'## {name}', ''] + _metric_table(values['conditions'])
        lines += ['', '### Top minus random', '']
        for metric, value in values['contrasts']['top_minus_random'].items():
            lines.append(f"- {metric}: {value['estimate']}; descriptive 95% interval {value['interval_95']}; "
                         f"{value['interviews']} interviews / {value['events']} events.")
        lines += ['', f"Random overlap: {values['overlap']}", '',
                  '### Length-bin sensitivity', '',
                  'Same informative interview intersection across all checkpoint seeds. Word counts are whitespace counts.', '']
        lines += _metric_table(values['length_sensitivity']['conditions'])
        lines += ['', json.dumps(values['length_sensitivity']['contrasts'], indent=2)]
    lines += ['', '## Heuristic category overlay', '',
              'Tags use questions plus answers; the model uses answers only. Categories may overlap. '
              'The v1 tags have not been established as human-validated future intent.', '',
              '| Category | Tagged segment frequency | Mean attention mass per interview |', '|---|---:|---:|']
    unique = segments.drop_duplicates(['interview_id', 'segment_index'])
    for category in CATEGORIES:
        count = int(unique.categories.map(lambda s: category in json.loads(s)).sum())
        matched = segments[segments.categories.map(lambda s: category in json.loads(s))]
        mass = matched.groupby('seed').weight.sum().reindex(sorted(segments.seed.unique()), fill_value=0)
        average_mass = float(mass.mean() / segments.interview_id.nunique()) if len(segments) else 0.
        lines.append(f'| {category} | {count}/{len(unique)} | {average_mass:.6f} |')
    lines += ['', 'Case selection and passages: [cases.md](cases.md).',
              f"Selection shortfalls: {cases.attrs.get('shortages', {})}", '']
    (output / 'REPORT.md').write_text('\n'.join(lines))
    case_lines = ['# Qualitative case worksheet', '',
                  'Cases are selected on attention seed 42 by a fixed rule; all checkpoint seeds are shown. '
                  'Question context and heuristic tags are not additional answer-model inputs.', '']
    for case in cases.itertuples():
        rows = effects[effects.interview_id.eq(case.interview_id)]
        info = rows.iloc[0]
        case_lines += [f'## {case.interview_id} — {case.bucket}', '',
            f'Event: {info.event_key}; stage: {info.stage}; target: {info.label:.6f} strokes relative to field.', '',
            '| Model | Seed | Full prediction | Top deletion | Error change |', '|---|---:|---:|---:|---:|']
        for row in rows[rows.condition.eq('top')].sort_values(['model', 'seed']).itertuples():
            case_lines.append(f'| {row.model} | {row.seed} | {row.full_prediction:.6f} | '
                              f'{row.prediction:.6f} | {row.error_change:+.6f} |')
        case_segments = segments[segments.interview_id.eq(case.interview_id)]
        for index, group in case_segments.groupby('segment_index', sort=True):
            segment = group.iloc[0]
            case_lines += ['', f'### Segment {index} ({segment.word_count} words)', '',
                'Question: ' + html.escape(segment.question), '',
                '> ' + html.escape(segment.answer).replace('\n', '\n> '), '',
                f'Tags: {segment.categories}. Pooling weights: ' +
                ', '.join(f'{r.seed}: {r.weight:.6f}' for r in group.sort_values('seed').itertuples()) + '.']
            if not case_deletions.empty:
                deletions = case_deletions[case_deletions.interview_id.eq(case.interview_id) &
                                          case_deletions.removed_index.eq(index)]
                case_lines += ['Deletion prediction / error change: ' + '; '.join(
                    f'{r.model} {r.seed}: {r.prediction:.6f} / {r.error_change:+.6f}'
                    for r in deletions.sort_values(['model', 'seed']).itertuples()) + '.']
        case_lines += ['', '**Interpretation:** Awaiting human review.', '']
    (output / 'cases.md').write_text('\n'.join(case_lines))
