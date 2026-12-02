"""Past-tournament scoring features with explicit temporal and split boundaries."""
from datetime import date
import argparse
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd

from .history_sources import code_revision, eligibility_reason, validate_events
from .dataset import load_snapshot, sha256

FEATURE_COLUMNS = ['history_mean_8', 'history_mean_50', 'history_std_50',
                   'history_n_rounds', 'history_missing', 'history_std_missing']
PROVENANCE_COLUMNS = ['interview_id', 'event_id', 'player_id', 'round', 'source_split',
                      'history_cutoff', 'completion_date', 'in_last_8', 'in_last_50']
AUDIT_COLUMNS = ['interview_id', 'history_cutoff', 'history_n_rounds',
                 'history_latest_completion_date']
REFERENCE_POLICY = 'training_and_unassigned_events; exclude_validation_and_test; prior_event_only'


def _date(value):
    try:
        result = date.fromisoformat(str(value))
        if result.isoformat() != str(value):
            raise ValueError
        return result
    except (ValueError, TypeError) as error:
        raise ValueError(f'Expected a calendar date YYYY-MM-DD, received {value!r}') from error


def _identities(frame, columns, label):
    if set(columns) - set(frame):
        raise ValueError(f'{label}: missing columns {sorted(set(columns) - set(frame))}')
    result = frame.copy()
    for column in columns:
        if result[column].isna().any() or result[column].astype(str).str.strip().eq('').any():
            raise ValueError(f'{label}: empty {column}')
        result[column] = result[column].astype(str)
    return result


def history_features(examples: pd.DataFrame, interviews: pd.DataFrame,
                     events: pd.DataFrame, rounds: pd.DataFrame, splits: pd.DataFrame):
    keys = ['interview_id', 'event_key', 'event_id', 'player_id']
    examples = _identities(examples, keys, 'examples')
    interviews = _identities(interviews, keys + ['interview_date'], 'interviews')
    if examples.interview_id.duplicated().any() or interviews.interview_id.duplicated().any():
        raise ValueError('Duplicate interview IDs')
    text = interviews.set_index('interview_id')
    if not examples.interview_id.isin(text.index).all():
        raise ValueError('Missing source interview for an example')
    selected = text.loc[examples.interview_id].reset_index()
    if not selected[keys].reset_index(drop=True).equals(examples[keys].reset_index(drop=True)):
        raise ValueError('Example/interview identity mismatch')

    splits = _identities(splits, ['event_key', 'split'], 'saved splits')
    if splits.event_key.duplicated().any() or not splits.split.isin(['train', 'validation', 'test']).all():
        raise ValueError('Invalid or duplicate saved split event')
    mapping = interviews[['event_key', 'event_id']].drop_duplicates()
    if mapping.event_key.duplicated().any():
        raise ValueError('Conflicting event IDs for a saved split event')
    if not splits.event_key.isin(mapping.event_key).all() or not examples.event_key.isin(splits.event_key).all():
        raise ValueError('Cannot resolve all saved split events to source event IDs')
    mapping = splits.merge(mapping, on='event_key', validate='one_to_one')
    if mapping.groupby('event_id').split.nunique().gt(1).any():
        raise ValueError('One source event appears in multiple saved splits')
    by_key = splits.set_index('event_key').split
    if 'split' in examples and not examples['split'].eq(examples.event_key.map(by_key)).all():
        raise ValueError('Example split disagrees with saved event splits')
    source_splits = mapping.drop_duplicates('event_id').set_index('event_id').split.to_dict()

    events = validate_events(events)
    policy = events.set_index('event_id').to_dict('index')
    if not examples.event_id.isin(events.event_id).all():
        raise ValueError('Missing current-event dates in history policy')
    if set(['round', 'relative_score', 'completion_date']) - set(rounds):
        raise ValueError('Historical rounds missing score/date columns')
    rounds = _identities(rounds, ['event_id', 'player_id', 'completion_date'], 'historical rounds')
    if rounds.duplicated(['event_id', 'player_id', 'round']).any():
        raise ValueError('Duplicate historical player-round')
    if not rounds['round'].isin([1, 2, 3, 4]).all():
        raise ValueError('History must contain regulation rounds 1–4')
    if not np.isfinite(rounds.relative_score.to_numpy(dtype=float)).all():
        raise ValueError('Nonfinite historical scores')
    for row in rounds[['event_id', 'completion_date']].drop_duplicates().itertuples(index=False):
        event = policy.get(row.event_id)
        if not event or eligibility_reason(event) or event['completion_date'] != row.completion_date:
            raise ValueError(f'{row.event_id}: history disagrees with eligible completion-date policy')
    rounds['source_split'] = rounds.event_id.map(source_splits).fillna('unassigned')
    rounds = rounds.loc[~rounds.source_split.isin(['validation', 'test'])].copy()
    rounds['_date'] = rounds.completion_date.map(_date)
    rounds = rounds.sort_values(['completion_date', 'round'], kind='stable')
    player_history = dict(tuple(rounds.groupby('player_id', sort=False)))
    empty = rounds.iloc[:0]
    features, provenance = [], []
    for row in examples.itertuples(index=False):
        cutoff = min(_date(text.loc[row.interview_id, 'interview_date']),
                     _date(policy[row.event_id]['start_date']))
        prior = player_history.get(row.player_id, empty)
        prior = prior.loc[(prior['_date'] < cutoff) & prior.event_id.ne(row.event_id)]
        if prior.groupby('completion_date').event_id.nunique().gt(1).any():
            raise ValueError(f'{row.player_id}: Ambiguous source-event completion order before {cutoff}')
        values = prior.relative_score.to_numpy(dtype=float)
        count = len(values)
        features.append(dict(interview_id=row.interview_id,
            history_cutoff=cutoff.isoformat(),
            history_latest_completion_date=prior.completion_date.iloc[-1] if count else None,
            history_mean_8=float(values[-8:].mean()) if count else np.nan,
            history_mean_50=float(values[-50:].mean()) if count else np.nan,
            history_std_50=float(values[-50:].std(ddof=1)) if count >= 2 else np.nan,
            history_n_rounds=count, history_missing=int(count == 0), history_std_missing=int(count < 2)))
        for index, source in enumerate(prior.itertuples(index=False)):
            provenance.append(dict(interview_id=row.interview_id, event_id=source.event_id,
                player_id=row.player_id, round=int(source.round), source_split=source.source_split,
                history_cutoff=cutoff.isoformat(), completion_date=source.completion_date,
                in_last_8=index >= count - 8, in_last_50=index >= count - 50))
    return (pd.DataFrame(features, columns=['interview_id'] + FEATURE_COLUMNS +
                        ['history_cutoff', 'history_latest_completion_date']),
            pd.DataFrame(provenance, columns=PROVENANCE_COLUMNS))


def _check_hashes(directory, hashes, label):
    for name, digest in hashes.items():
        if Path(name).name != name or not (directory / name).is_file() or sha256(directory / name) != digest:
            raise ValueError(f'{label} hash changed or invalid: {name}')


def extend_snapshot(source: Path, history: Path, output: Path) -> dict:
    source, history, output = Path(source), Path(history), Path(output)
    if output.exists():
        raise ValueError('Use a new snapshot directory; the output already exists')
    required = {'prediction_dataset.parquet', 'interviews.parquet', 'scores.parquet',
                'event_splits.csv', 'manifest.json'}
    missing = sorted(name for name in required if not (source / name).is_file())
    if missing:
        raise ValueError(f'Missing required parent snapshot files: {missing}')
    # Freeze identities before reading inputs so later changes cannot be certified
    # as the source of features calculated from an earlier version.
    parent_hashes = {p.name: sha256(p) for p in sorted(source.iterdir()) if p.is_file()}
    parent_manifest = json.loads((source / 'manifest.json').read_text())
    history_manifest_hash = sha256(history / 'manifest.json')
    history_manifest = json.loads((history / 'manifest.json').read_text())
    recorded = history_manifest.get('files', {})
    if not {'events.csv', 'history_rounds.parquet'}.issubset(recorded):
        raise ValueError('History manifest must hash events.csv and history_rounds.parquet')
    history_hashes = {**recorded, 'manifest.json': history_manifest_hash}
    _check_hashes(history, history_hashes, 'History input')
    # Validate the saved split contract before deriving any features.
    data, _ = load_snapshot(source)
    if set(FEATURE_COLUMNS) & set(data):
        raise ValueError('Source snapshot already contains history; use the original parent snapshot')
    interviews = pd.read_parquet(source / 'interviews.parquet')
    events = pd.read_csv(history / 'events.csv', dtype=str, keep_default_na=False)
    rounds = pd.read_parquet(history / 'history_rounds.parquet')
    splits = pd.read_csv(source / 'event_splits.csv', dtype=str, keep_default_na=False)
    features, provenance = history_features(data, interviews, events, rounds, splits)
    _check_hashes(source, parent_hashes, 'Source snapshot')
    _check_hashes(history, history_hashes, 'History input')
    enriched = data.copy()
    if features.interview_id.tolist() != data.interview_id.tolist():
        raise ValueError('History feature IDs do not preserve snapshot order')
    for column in FEATURE_COLUMNS:
        enriched[column] = features[column].to_numpy()
    manifest = dict(schema_version=2, code_revision=code_revision(),
        parent_snapshot=str(source.resolve()), parent_snapshot_hashes=parent_hashes,
        parent_manifest=parent_manifest, history_manifest=history_manifest,
        history_manifest_sha256=history_manifest_hash,
        windows=[8, 50], variability_ddof=1, reference_policy=REFERENCE_POLICY,
        cutoff_policy='completion_date < min(interview_date, current_event_start_date)',
        examples=len(data), events=int(data.event_key.nunique()),
        examples_without_history=int(enriched.history_missing.sum()))
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f'.{output.name}-', dir=output.parent))
    try:
        for name in parent_hashes:
            if name not in ['prediction_dataset.parquet', 'manifest.json']:
                shutil.copy2(source / name, temporary / name)
        enriched.to_parquet(temporary / 'prediction_dataset.parquet', index=False)
        provenance.to_parquet(temporary / 'history_provenance.parquet', index=False)
        features[AUDIT_COLUMNS].to_parquet(temporary / 'history_example_audit.parquet', index=False)
        shutil.copy2(history / 'events.csv', temporary / 'history_events.csv')
        shutil.copy2(history / 'history_rounds.parquet', temporary / 'history_rounds.parquet')
        copied_hashes = {name: digest for name, digest in parent_hashes.items()
                         if name not in ['prediction_dataset.parquet', 'manifest.json']}
        copied_hashes.update({'history_events.csv': recorded['events.csv'],
                              'history_rounds.parquet': recorded['history_rounds.parquet']})
        _check_hashes(temporary, copied_hashes, 'Copied input')
        manifest['files'] = {p.name: sha256(p) for p in sorted(temporary.iterdir())}
        (temporary / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        _check_hashes(source, parent_hashes, 'Source snapshot')
        _check_hashes(history, history_hashes, 'History input')
        if output.exists():
            raise ValueError('Output exists; use a new snapshot directory')
        temporary.rename(output)
    except BaseException:
        shutil.rmtree(temporary)
        raise
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--history', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = extend_snapshot(args.snapshot, args.history, args.output)
    print(json.dumps({key: manifest[key] for key in
                     ['examples', 'events', 'examples_without_history', 'reference_policy']}, indent=2))


if __name__ == '__main__':
    main()
