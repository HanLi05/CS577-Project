"""Prediction-year selection without rebuilding snapshots, splits, or history."""
from pathlib import Path
import hashlib
import numpy as np

DEFAULT_START_YEAR = 2015
DEFAULT_END_YEAR = 2025


def selected_years(config, available=None):
    """Resolve explicit years or an inclusive range; legacy configs select all."""
    has_list = 'years' in config
    has_range = 'start_year' in config or 'end_year' in config
    if has_list and has_range:
        raise ValueError('Use years OR start_year/end_year, not both')
    if has_list:
        years = config['years']
        if not isinstance(years, list) or not years:
            raise ValueError('years must be a nonempty list of integer years')
    elif has_range:
        start = config.get('start_year', DEFAULT_START_YEAR)
        end = config.get('end_year', DEFAULT_END_YEAR)
        if type(start) is not int or type(end) is not int or not 1000 <= start <= end <= 9999:
            raise ValueError('Year range must contain ascending four-digit integers')
        years = list(range(start, end + 1))
    else:
        return sorted({int(year) for year in available}) if available is not None else None
    if any(type(year) is not int or not 1000 <= year <= 9999 for year in years):
        raise ValueError('years must contain four-digit integers')
    years = sorted(set(years))
    if available is not None:
        missing = sorted(set(years) - set(available))
        if missing:
            raise ValueError(f'Requested years absent from snapshot: {missing}')
    return years


def year_mask(config, full):
    # No selection preserves legacy preparation even for custom snapshots.
    if not any(key in config for key in ('years', 'start_year', 'end_year')):
        return np.ones(len(full), dtype=bool)
    values = full.year.astype(str)
    if not values.str.fullmatch(r'[0-9]{4}').all():
        raise ValueError('Snapshot years must be four-digit integers')
    values = values.astype(int)
    return values.isin(selected_years(config, values.unique())).to_numpy()


def year_slug(years):
    """Canonical path component: contiguous range or explicit sorted selection."""
    if len(years) > 1 and years == list(range(years[0], years[-1] + 1)):
        return f'{years[0]}_{years[-1]}'
    return '+'.join(str(year) for year in years)


def record_year_selection(config, full, keep, output):
    """Audit year selection and final membership, without exporting held-out labels."""
    config = dict(config)
    by_year = year_mask(config, full)
    audit = full[['event_key', 'year', 'split']].copy()
    audit['selected_by_year'] = by_year
    audit['examples'] = 1
    audit['included_examples'] = np.asarray(keep, dtype=int)
    audit = audit.groupby(['event_key', 'year', 'split', 'selected_by_year'],
                          as_index=False, sort=True)[['examples', 'included_examples']].sum()
    path = Path(output) / 'year_selection.csv'
    audit.to_csv(path, index=False)
    config['year_selection_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    config['year_selection'] = dict(
        years=selected_years(config, full.year.astype(int).unique()),
        examples_before=len(full), examples_in_years=int(by_year.sum()),
        examples_retained=int(np.asarray(keep).sum()),
        events_retained=int(audit.included_examples.gt(0).sum()),
        by_split={str(split): dict(examples=int(rows.included_examples.sum()),
                                  events=int(rows.included_examples.gt(0).sum()))
                  for split, rows in audit.groupby('split')},
        interpretation='Prediction years filter all splits; saved split assignments and prior scoring history remain fixed')
    return config


def verify_year_selection(config, output):
    digest = config.get('year_selection_sha256')
    if digest:
        path = Path(output) / 'year_selection.csv'
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError('Year selection audit changed during fitting')
