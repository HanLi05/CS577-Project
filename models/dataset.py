"""Construct leakage-aware prediction examples and persist event-grouped splits."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

SCORE_KEYS = ['event_key', 'event_id', 'player_id', 'round']
EXAMPLE_COLUMNS = ['interview_id', 'event_key', 'event_id', 'player_id', 'year', 'stage',
                   'current_round', 'current_relative', 'tournament_average', 'target',
                   'target_strokes', 'target_field_mean']


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_examples(interviews, scores):
    """One interview per player/event/stage; require full current history and target."""
    scores = scores.loc[scores.complete.eq(True) & scores.strokes.notna()].copy()
    scores['round'] = scores['round'].astype(int)
    if scores.duplicated(SCORE_KEYS).any():
        raise ValueError('Duplicate complete player-round scores')
    if interviews.interview_id.duplicated().any():
        raise ValueError('Duplicate interview IDs')
    scores['field_mean'] = scores.groupby(['event_key', 'event_id', 'round']).strokes.transform('mean')
    scores['relative'] = scores.strokes - scores.field_mean
    index = scores.set_index(SCORE_KEYS)
    rows, exclusions = [], []
    for row in interviews.sort_values('interview_id').itertuples(index=False):
        current = 0 if row.interview_stage == 'pre_round_1' else int(row.round)
        prefix = (row.event_key, row.event_id, row.player_id)
        reason = ''
        if current == 4:
            reason = 'final_round'
        elif current not in (0, 1, 2, 3):
            reason = 'invalid_round'
        elif (*prefix, current + 1) not in index.index:
            reason = 'missing_target'
        elif any((*prefix, r) not in index.index for r in range(1, current + 1)):
            reason = 'missing_current_history'
        if reason:
            exclusions.append(dict(interview_id=row.interview_id, reason=reason))
            continue
        target = index.loc[(*prefix, current + 1)]
        history = [index.loc[(*prefix, r), 'relative'] for r in range(1, current + 1)]
        rows.append(dict(interview_id=row.interview_id, event_key=row.event_key,
                         event_id=row.event_id, player_id=row.player_id, year=str(row.year),
                         stage='pre' if current == 0 else 'post', current_round=current,
                         current_relative=history[-1] if history else np.nan,
                         tournament_average=float(np.mean(history)) if history else np.nan,
                         target=float(target.relative), target_strokes=float(target.strokes),
                         target_field_mean=float(target.field_mean)))
    data = pd.DataFrame(rows, columns=EXAMPLE_COLUMNS)
    duplicated = data.duplicated(['event_key', 'player_id', 'current_round'])
    exclusions.extend(dict(interview_id=i, reason='duplicate_player_event_round')
                      for i in data.loc[duplicated, 'interview_id'])
    return data.loc[~duplicated].reset_index(drop=True), pd.DataFrame(
        exclusions, columns=['interview_id', 'reason'])


def assign_splits(data, seed=42, existing_splits=None):
    """Random event groups; optionally preserve old assignments and split only additions."""
    events = np.array(sorted(data.event_key.unique()))
    if len(events) < 3:
        raise ValueError('At least three events are needed for train/validation/test')
    mapping = {}
    if existing_splits is not None:
        required = {'event_key', 'split'}
        if not required.issubset(existing_splits):
            raise ValueError('Preserved splits require event_key and split columns')
        if (existing_splits.event_key.isna().any() or existing_splits.event_key.eq('').any()
                or existing_splits.event_key.duplicated().any()
                or not existing_splits.split.isin(['train', 'validation', 'test']).all()):
            raise ValueError('Preserved splits contain invalid or duplicate event assignments')
        mapping = dict(zip(existing_splits.event_key, existing_splits.split))
        if set(mapping) - set(events):
            raise ValueError('Preserved split events are absent from the expanded cohort')
        events = np.array([event for event in events if event not in mapping])
    np.random.default_rng(seed).shuffle(events)
    held_out = round(.1 * len(events)) if existing_splits is not None else max(1, round(.1 * len(events)))
    mapping.update({event: ('test' if i < held_out else 'validation' if i < 2 * held_out else 'train')
                    for i, event in enumerate(events)})
    if set(mapping.values()) != {'train', 'validation', 'test'}:
        raise ValueError('Preserved and added splits must contain train, validation and test events')
    result = data.copy()
    result['split'] = result.event_key.map(mapping)
    splits = pd.DataFrame([dict(event_key=e, split=s) for e, s in sorted(mapping.items())])
    return result, splits


def load_snapshot(directory):
    directory = Path(directory)
    manifest_path = directory / 'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        for name, digest in manifest.get('files', {}).items():
            if Path(name).name != name or not (directory / name).is_file() or sha256(directory / name) != digest:
                raise ValueError(f'Snapshot file hash changed or invalid: {name}')
    data = pd.read_parquet(directory / 'prediction_dataset.parquet')
    interviews = pd.read_parquet(directory / 'interviews.parquet')
    splits = pd.read_csv(directory / 'event_splits.csv', dtype=str, keep_default_na=False)
    if data.interview_id.duplicated().any() or interviews.interview_id.duplicated().any():
        raise ValueError('Duplicate interview IDs in snapshot')
    if splits.event_key.duplicated().any():
        raise ValueError('Duplicate split event')
    expected = data.event_key.map(splits.set_index('event_key').split)
    if not expected.equals(data.split) or data.groupby('event_key').split.nunique().max() != 1:
        raise ValueError('Saved event splits do not agree with prediction rows')
    if set(data.split) != {'train', 'validation', 'test'}:
        raise ValueError('Snapshot must have nonempty train, validation and test splits')
    text = interviews.set_index('interview_id').loc[data.interview_id].reset_index()
    return data, text



def prepare_task_data(config):
    from .screening import tournament_mask, screening_mode
    from .years import year_mask
    if not isinstance(config.get('development_only', False), bool):
        raise ValueError('development_only must be a boolean')
    screening_mode(config)
    full, text = load_snapshot(config['data'])
    task, outcome = config['task'], config.get('outcome', 'next')
    keep = (full.stage.eq('post').to_numpy() if task == 'classification' or outcome != 'next'
            else np.ones(len(full), dtype=bool))
    keep = keep & year_mask(config, full) & tournament_mask(config, full)
    if config.get('development_only', False):
        keep = keep & full.split.isin(['train', 'validation']).to_numpy()
    data, text = full.loc[keep].reset_index(drop=True), text.loc[keep].reset_index(drop=True)
    if not {'train', 'validation'}.issubset(set(data.split)):
        raise ValueError('Task requires nonempty training and validation rows')
    if task == 'classification':
        y = (data.target.to_numpy() < data.current_relative.to_numpy() - 1e-9).astype(int)
    elif outcome == 'next':
        y = data.target.to_numpy()
    elif outcome == 'current_relative':
        y = data.current_relative.to_numpy()
    elif outcome == 'current_strokes':
        import pandas as pd
        scores = pd.read_parquet(Path(config['data']) / 'scores.parquet')
        scores['round'] = scores['round'].astype(int)
        index = scores.set_index(['event_key', 'event_id', 'player_id', 'round'])
        y = np.array([index.loc[(r.event_key, r.event_id, r.player_id, r.current_round), 'strokes']
                      for r in data.itertuples()])
    else:
        raise ValueError(f'Unknown outcome: {outcome}')
    if not np.isfinite(y).all():
        raise ValueError('Nonfinite targets')
    return full, data, text, keep, y



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--interviews', default='data/processed/dataset.parquet')
    parser.add_argument('--scores', default='data/processed/scores.parquet')
    parser.add_argument('--eligibility', default='data/decisions/pga_events.csv')
    parser.add_argument('--start-year', type=int, default=2015)
    parser.add_argument('--end-year', type=int, default=2025)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--preserve-splits', type=Path,
                        help='Keep these saved event assignments; randomize only newly added events')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise ValueError('Use a new snapshot directory; existing snapshots/splits are never overwritten')
    if args.start_year > args.end_year:
        raise ValueError('Year range must be ascending')
    eligibility = pd.read_csv(args.eligibility, dtype=str, keep_default_na=False)
    allowed = eligibility.loc[
        eligibility.decision.eq('approve') & eligibility.review_flag.eq('') &
        eligibility.year.astype(int).between(args.start_year, args.end_year), 'event_key']
    interviews = pd.read_parquet(args.interviews)
    scores = pd.read_parquet(args.scores)
    interviews = interviews.loc[interviews.event_key.isin(allowed)].copy()
    scores = scores.loc[scores.event_key.isin(allowed)].copy()
    data, exclusions = build_examples(interviews, scores)
    previous = (pd.read_csv(args.preserve_splits, dtype=str, keep_default_na=False)
                if args.preserve_splits else None)
    data, splits = assign_splits(data, args.seed, existing_splits=previous)
    output.mkdir(parents=True)
    data.to_parquet(output / 'prediction_dataset.parquet', index=False)
    interviews.to_parquet(output / 'interviews.parquet', index=False)
    scores.to_parquet(output / 'scores.parquet', index=False)
    splits.to_csv(output / 'event_splits.csv', index=False)
    exclusions.to_csv(output / 'exclusions.csv', index=False)
    manifest = dict(seed=args.seed, years=[args.start_year, args.end_year], examples=len(data),
                    events=data.event_key.nunique(), split_policy='random event-grouped 80/10/10',
                    inputs={str(p): sha256(p) for p in [args.interviews, args.scores, args.eligibility]},
                    timing='Inherited schedule-based assignments; not independently verified')
    if args.preserve_splits:
        manifest.update(split_policy='preserved existing events; new events random grouped 80/10/10',
                        preserved_split_events=len(previous))
        manifest['inputs'][str(args.preserve_splits)] = sha256(args.preserve_splits)
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
