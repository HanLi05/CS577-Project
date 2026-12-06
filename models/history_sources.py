"""Build a full-field scoring corpus from explicitly eligible source events."""
import argparse
import json
from pathlib import Path
import subprocess

import pandas as pd

from golf_matching.preprocessing import round_scores
from golf_matching.sources import Cache, RELEASES, fetch_asset, release_assets
from .dataset import sha256

EVENT_COLUMNS = ['event_id', 'tournament', 'start_date', 'completion_date', 'decision',
                 'format_status', 'course_status', 'date_status', 'evidence', 'reason']
ROUND_COLUMNS = ['event_id', 'player_id', 'round', 'strokes', 'field_mean',
                 'relative_score', 'field_size', 'completion_date']
AUDIT_COLUMNS = ['event_id', 'player_id', 'round', 'reason']


def code_revision():
    """Git commit for provenance; 'unavailable' outside a git checkout (e.g. the submission zip)."""
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True, stderr=subprocess.DEVNULL,
                                       cwd=Path(__file__).resolve().parents[1]).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return 'unavailable'



def validate_events(events):
    missing = set(EVENT_COLUMNS) - set(events)
    if missing:
        raise ValueError(f'Event policy missing columns: {sorted(missing)}')
    events = events.copy().fillna('')
    for column in EVENT_COLUMNS:
        events[column] = events[column].astype(str).str.strip()
    if events.event_id.eq('').any() or events.event_id.duplicated().any():
        raise ValueError('Duplicate or empty event ID in history policy')
    if not events.decision.isin(['include', 'exclude', 'pending']).all():
        raise ValueError('Event decision must be include, exclude, or pending')
    for row in events.itertuples(index=False):
        try:
            start = pd.Timestamp(row.start_date)
            if pd.isna(start) or start.tzinfo is not None:
                raise ValueError
            if row.completion_date:
                end = pd.Timestamp(row.completion_date)
                if pd.isna(end) or end.tzinfo is not None or end < start:
                    raise ValueError
        except (ValueError, TypeError) as error:
            raise ValueError(f'{row.event_id}: invalid start/completion date') from error
    return events


def event_inventory(schedules):
    """Scheduled end dates are suggestions, never completion evidence."""
    data = schedules[['event_id', 'tournament_name', 'start_date', 'end_date']].copy()
    for name in data:
        data[name] = data[name].astype(str)
    data = data.drop_duplicates()
    if data.event_id.duplicated().any():
        raise ValueError('Conflicting schedule records for an event')
    result = data.rename(columns={'tournament_name': 'tournament', 'end_date': 'scheduled_end_date'})
    for column in EVENT_COLUMNS:
        if column not in result:
            result[column] = ''
    result['decision'] = 'pending'
    result['reason'] = 'Source format, course comparability, and completion date require evidence'
    return result[EVENT_COLUMNS + ['scheduled_end_date']].sort_values(['start_date', 'event_id']).reset_index(drop=True)


def load_annual_scores(root: Path, years: list[int], offline: bool = False):
    if not years or any(not 1900 <= y <= 2100 for y in years):
        raise ValueError('Provide at least one valid source year')
    cache = Cache(Path(root) / 'data/raw/http', offline=offline)
    assets = release_assets(cache)
    frames = {'holes': [], 'schedule': []}
    metadata = {'release_index_sha256': sha256(cache.fetch(RELEASES)), 'assets': {}}
    for year in sorted(set(years)):
        for kind in frames:
            name = f'{kind}_{year}.parquet'
            path = fetch_asset(cache, assets, name)
            frame = pd.read_parquet(path)
            if kind == 'holes':
                # Explicit raw-score selection excludes ratings and retrospective derived fields.
                frame = frame[['tournament_id', 'player_id', 'player_name', 'round', 'hole', 'score', 'par']].copy()
                frame['source_year'] = year
            frames[kind].append(frame)
            metadata['assets'][name] = {'url': assets[name]['browser_download_url'],
                                        'sha256': sha256(path), 'bytes': path.stat().st_size}
    return (pd.concat(frames['holes'], ignore_index=True),
            pd.concat(frames['schedule'], ignore_index=True), metadata)


def eligibility_reason(row):
    if row['decision'] != 'include':
        return f"event_{row['decision']}"
    expected = {'format_status': 'individual_stroke_play',
                'course_status': 'same_course_per_round', 'date_status': 'verified'}
    for column, value in expected.items():
        if row[column] != value:
            return f'unsupported_{column}'
    if not row['completion_date'] or not row['evidence']:
        return 'missing_completion_evidence'
    return ''


def build_history_rounds(holes: pd.DataFrame, events: pd.DataFrame):
    events = validate_events(events)
    needed = ['tournament_id', 'player_id', 'player_name', 'round', 'hole', 'score', 'par']
    if set(needed) - set(holes):
        raise ValueError(f'Holes missing columns: {sorted(set(needed) - set(holes))}')
    raw = holes[needed].copy()
    for column in ['tournament_id', 'player_id']:
        if raw[column].isna().any() or raw[column].astype(str).str.strip().eq('').any():
            raise ValueError(f'Empty {column} in hole scores')
        raw[column] = raw[column].astype(str)
    for column in ['round', 'hole', 'score', 'par']:
        raw[column] = pd.to_numeric(raw[column], errors='coerce')
    raw = raw.loc[raw['round'].isin([1, 2, 3, 4])]
    policy = events.set_index('event_id').to_dict('index')
    records, exclusions = [], []
    for event_id, group in raw.groupby('tournament_id', sort=True):
        event = policy.get(event_id)
        reason = eligibility_reason(event) if event else 'event_not_in_policy'
        if reason:
            exclusions.append(dict(event_id=event_id, player_id='', round='', reason=reason))
            continue
        key = ['player_id', 'round', 'hole']
        values = group.drop_duplicates(key + ['score', 'par'])
        if values.duplicated(key).any():
            raise ValueError(f'{event_id}: Conflicting hole scores across source records')
        scored = round_scores(values, f'score:{event_id}', event_id, event['start_date'][:4])
        for row in scored.loc[~scored.complete].itertuples(index=False):
            exclusions.append(dict(event_id=event_id, player_id=row.player_id,
                                   round=row.round, reason='incomplete_round'))
        scored = scored.loc[scored.complete].copy()
        if scored.empty:
            continue
        scored['round'] = scored['round'].astype(int)
        scored['field_size'] = scored.groupby('round').player_id.transform('size')
        for rnd in scored.loc[scored.field_size.lt(2), 'round'].unique():
            exclusions.append(dict(event_id=event_id, player_id='', round=int(rnd),
                                   reason='insufficient_field'))
        scored = scored.loc[scored.field_size.ge(2)].copy()
        scored['field_mean'] = scored.groupby('round').strokes.transform('mean')
        scored['relative_score'] = scored.strokes - scored.field_mean
        scored['completion_date'] = event['completion_date']
        records.extend(scored[ROUND_COLUMNS].to_dict('records'))
    return (pd.DataFrame(records, columns=ROUND_COLUMNS),
            pd.DataFrame(exclusions, columns=AUDIT_COLUMNS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--start-year', type=int, default=2013)
    parser.add_argument('--end-year', type=int, default=2025)
    parser.add_argument('--events', type=Path, help='Reviewed source-event policy CSV')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a new output directory; history corpora are never overwritten')
    if args.start_year > args.end_year:
        parser.error('Year range must be ascending')
    holes, schedules, provenance = load_annual_scores(args.root,
        list(range(args.start_year, args.end_year + 1)), args.offline)
    inventory = event_inventory(schedules)
    events = (pd.read_csv(args.events, dtype=str, keep_default_na=False)
              if args.events else inventory)
    rounds, audit = build_history_rounds(holes, events)
    manifest = dict(schema_version=1, code_revision=code_revision(),
                    years=[args.start_year, args.end_year], sources=provenance,
                    policy_input_sha256=sha256(args.events) if args.events else None,
                    events_with_rounds=int(rounds.event_id.nunique()), rounds=len(rounds),
                    exclusions=audit.reason.value_counts().to_dict())
    args.output.mkdir(parents=True)
    rounds.to_parquet(args.output / 'history_rounds.parquet', index=False)
    events.to_csv(args.output / 'events.csv', index=False)
    inventory.to_csv(args.output / 'candidate_events.csv', index=False)
    audit.to_csv(args.output / 'exclusions.csv', index=False)
    manifest['files'] = {p.name: sha256(p) for p in sorted(args.output.iterdir())}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
