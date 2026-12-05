"""Apply a supplied event-level heuristic without changing the frozen snapshot."""
import csv
import hashlib
from io import BytesIO, StringIO
from pathlib import Path

import pandas as pd

POLICY_COLUMNS = ['event_key', 'event_id', 'year', 'tournament', 'exclude']


def screening_mode(config):
    mode = config.get('tournament_filter', 'all')
    if mode not in ('all', 'screened'):
        raise ValueError('tournament_filter must be all or screened')
    if mode == 'screened' and not config.get('tournament_exclusions'):
        raise ValueError('screened mode requires tournament_exclusions')
    return mode


def load_exclusions(path, expected_sha256=None):
    # Parse the same bytes whose identity is recorded; do not hash after reading.
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError('Tournament exclusion policy hash changed')
    # pandas renames duplicate headers, which could hide conflicting decisions.
    reader = csv.reader(StringIO(raw.decode('utf-8-sig')))
    header = next((row for row in reader if any(value.strip() for value in row)), [])
    if len(header) != len(set(header)):
        raise ValueError('Duplicate tournament policy column names')
    policy = pd.read_csv(BytesIO(raw), dtype=str, keep_default_na=False)
    missing = set(POLICY_COLUMNS) - set(policy)
    if missing:
        raise ValueError(f'Missing tournament policy columns: {sorted(missing)}')
    if policy.empty:
        raise ValueError('Tournament exclusion policy is empty')
    for column in POLICY_COLUMNS:
        values = policy[column]
        if values.eq('').any() or values.str.strip().ne(values).any():
            raise ValueError(f'Empty or whitespace-padded tournament policy {column}')
    if policy.event_key.duplicated().any() or policy.event_id.duplicated().any():
        raise ValueError('Duplicate tournament event_key or event_id')
    if not policy.exclude.isin(['yes', 'no']).all():
        raise ValueError('Tournament exclude flags must be yes or no; unresolved entries cannot pass')
    if not policy.year.str.fullmatch(r'[0-9]{4}').all() or not policy.event_id.str.fullmatch(r'[0-9]+').all():
        raise ValueError('Tournament years and ESPN IDs must be numeric strings')
    if not policy.event_key.eq(policy.year + ':' + policy.tournament).all():
        raise ValueError('Tournament event_key/year/name identity is inconsistent')
    policy.attrs['sha256'] = digest
    return policy


def event_screening(config, full):
    """One audit row per existing snapshot event; never adds policy-only events."""
    mode = screening_mode(config)
    keys = ['event_key', 'event_id', 'year', 'split']
    if set(keys + ['stage']) - set(full) or full[keys].isna().any().any():
        raise ValueError('Snapshot event identity is incomplete')
    audit = full[keys].drop_duplicates().reset_index(drop=True).copy()
    if audit.event_key.duplicated().any():
        raise ValueError('Snapshot event identity or split is inconsistent')
    audit['examples'] = audit.event_key.map(full.groupby('event_key').size())
    for stage in ['pre', 'post']:
        counts = full.loc[full.stage.eq(stage)].groupby('event_key').size()
        audit[stage + '_examples'] = audit.event_key.map(counts).fillna(0).astype(int)
    policy_path = config.get('tournament_exclusions')
    if policy_path:
        policy = load_exclusions(policy_path, config.get('tournament_exclusions_sha256'))
        if not audit.event_key.isin(policy.event_key).all():
            missing = audit.loc[~audit.event_key.isin(policy.event_key), 'event_key'].tolist()
            raise ValueError(f'Tournament policy coverage is incomplete: {missing}')
        by_key = policy.set_index('event_key')
        for column in ['event_id', 'year']:
            if not audit[column].astype(str).eq(audit.event_key.map(by_key[column])).all():
                raise ValueError(f'Tournament policy/snapshot {column} identity mismatch')
        audit['exclude'] = audit.event_key.map(by_key.exclude)
        audit.attrs['policy_sha256'] = policy.attrs['sha256']
        audit.attrs['policy_events'] = len(policy)
        audit.attrs['policy_flagged_events'] = int(policy.exclude.eq('yes').sum())
    else:
        audit['exclude'] = 'unreviewed'
    audit['selected'] = True if mode == 'all' else audit.exclude.eq('no')
    audit.attrs['mode'] = mode
    return audit


def tournament_mask(config, full):
    audit = event_screening(config, full)
    selected = audit.set_index('event_key').selected
    return full.event_key.map(selected).to_numpy(dtype=bool)


def screening_summary(audit):
    def counts(rows):
        selected = rows.loc[rows.selected]
        return dict(events_before=len(rows), events_retained=len(selected),
                    events_removed=len(rows) - len(selected),
                    examples_before=int(rows.examples.sum()),
                    examples_retained=int(selected.examples.sum()),
                    examples_removed=int(rows.examples.sum() - selected.examples.sum()))
    return dict(mode=audit.attrs['mode'], **counts(audit),
                by_split={str(split): counts(rows) for split, rows in audit.groupby('split')},
                by_year={str(year): counts(rows) for year, rows in audit.groupby('year')},
                policy_sha256=audit.attrs.get('policy_sha256'),
                policy_events=audit.attrs.get('policy_events'),
                policy_flagged_events=audit.attrs.get('policy_flagged_events'),
                interpretation='User-supplied AI-assisted scheduling heuristic; no means no confirmed exception identified',
                history_policy='Preserved original historical features and reference pool')


def freeze_screening(config):
    """Return a config tied to the exact policy used before fitting starts."""
    frozen = dict(config, tournament_filter=screening_mode(config))
    path = frozen.get('tournament_exclusions')
    if path:
        policy = load_exclusions(path, frozen.get('tournament_exclusions_sha256'))
        frozen['tournament_exclusions_sha256'] = policy.attrs['sha256']
    elif frozen.get('tournament_exclusions_sha256'):
        raise ValueError('A tournament exclusion hash requires tournament_exclusions')
    return frozen


def verify_run_screening(config, output):
    """Detect policy/audit changes before any predictions or metrics are saved."""
    if config.get('tournament_exclusions'):
        if not config.get('tournament_exclusions_sha256'):
            raise ValueError('Tournament exclusion policy hash was not frozen before fitting')
        load_exclusions(config['tournament_exclusions'], config['tournament_exclusions_sha256'])
    for name, digest in config.get('screening_artifact_hashes', {}).items():
        path = Path(output) / name
        if Path(name).name != name or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Tournament screening artifact hash changed: {name}')


def record_screening(config, full, output):
    """Write a cohort audit and policy copy, preserving the original CSV bytes."""
    config = freeze_screening(config)
    output = Path(output)
    audit = event_screening(config, full)
    audit_path = output / 'tournament_screening.csv'
    audit.to_csv(audit_path, index=False)
    config['tournament_screening'] = screening_summary(audit)
    config['screening_artifact_hashes'] = {
        audit_path.name: hashlib.sha256(audit_path.read_bytes()).hexdigest()}
    if config.get('tournament_exclusions'):
        raw = Path(config['tournament_exclusions']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != config['tournament_exclusions_sha256']:
            raise ValueError('Tournament exclusion policy hash changed before copying')
        name = 'tournament_exclusions.csv'
        (output / name).write_bytes(raw)
        config['screening_artifact_hashes'][name] = config['tournament_exclusions_sha256']
    verify_run_screening(config, output)
    return config
