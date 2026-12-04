"""Assess historical source events from cached ESPN final-event metadata.

This verifies provider records, not individual interview timing or every weather
interruption. Decisions and their evidence stay separate from human validation.
"""
import argparse
from datetime import date
import json
from pathlib import Path
import re

import pandas as pd
import requests

from golf_matching.preprocessing import normalize
from golf_matching.sources import Cache, CacheError
from .dataset import sha256
from .history_sources import EVENT_COLUMNS, validate_events

METHOD = 'espn_final_metadata_v1'


def preserved_policy_rows(candidates, existing):
    """Retain reviewed decisions verbatim, including explicit local-date overrides."""
    existing = validate_events(existing)
    if candidates.event_id.duplicated().any():
        raise ValueError('Inventory contains duplicate event IDs')
    inventory = candidates.set_index('event_id')
    rows = {}
    for row in existing.to_dict('records'):
        eid = row['event_id']
        if eid not in inventory.index:
            raise ValueError(f'Preserved policy event {eid} is absent from the inventory')
        candidate = inventory.loc[eid]
        if (normalize(row['tournament']) != normalize(candidate.tournament)
                or row['start_date'][:4] != candidate.start_date[:4]):
            raise ValueError(f'Preserved policy event {eid} has a conflicting inventory identity')
        rows[eid] = row
    return rows


def assess_event(candidate, metadata, evidence_url, source_hash):
    row = {column: candidate.get(column, '') for column in EVENT_COLUMNS}
    row.update(decision='pending', format_status='', course_status='', date_status='',
               completion_date='', review_method=METHOD,
               evidence=f'{evidence_url} ; sha256={source_hash}')

    def reject(reason, decision='pending'):
        return dict(row, decision=decision, reason=reason)

    name = candidate['tournament'].lower()
    # Conservative guards also catch incomplete/misclassified provider metadata.
    if (re.search(r'tour championship|barracuda|reno.tahoe|ryder|presidents cup|world cup|shootout|qbe|pnc', name)
            or ('zurich' in name and int(candidate['start_date'][:4]) >= 2017)):
        return reject('Excluded scoring-format exception under initial history policy', 'exclude')
    if re.search(r'pebble beach|farmers insurance|humana|careerbuilder|american express|bob hope|mcgladrey|rsm classic', name):
        return reject('Multi-course event requires a separate course-adjustment policy', 'exclude')
    if str(metadata.get('id')) != candidate['event_id'] or normalize(metadata.get('name', '')) != normalize(candidate['tournament']):
        return reject('Provider event identity/name does not agree with the scoring schedule')
    status = metadata.get('status', {}).get('type', {})
    if status.get('completed') is not True or status.get('name') != 'STATUS_FINAL':
        return reject('Provider does not establish a completed final event')
    competitions = metadata.get('competitions', [])
    if len(competitions) != 1:
        return reject('Expected one individual regulation competition')
    competition = competitions[0]
    players = competition.get('competitors', [])
    if (competition.get('scoringSystem', {}).get('name') != 'Medal' or not players
            or any(p.get('type') != 'athlete' for p in players)):
        return reject('Provider does not establish individual medal scoring', 'exclude')
    row['format_status'] = 'individual_stroke_play'
    courses = metadata.get('courses', [])
    if len(courses) != 1 or {h.get('number') for h in courses[0].get('holes', [])} != set(range(1, 19)):
        return reject('Provider does not establish a single 18-hole course')
    row['course_status'] = 'same_course_per_round'
    start, end = str(metadata.get('date', ''))[:10], str(metadata.get('endDate', ''))[:10]
    try:
        if date.fromisoformat(end) < date.fromisoformat(start):
            raise ValueError
    except ValueError:
        return reject('Invalid provider completion dates')
    if (start != candidate['start_date'] or end != candidate['scheduled_end_date']
            or str(competition.get('endDate', ''))[:10] != end):
        return reject('Provider and cached event dates conflict; needs explicit resolution')
    row.update(completion_date=end, date_status='verified', decision='include',
               reason='Final provider event/end date, individual Medal competitors, and one 18-hole course; no independent interview timing review')
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', type=Path, required=True)
    parser.add_argument('--scored-events', type=Path, help='Corpus exclusions.csv identifying events with raw scores')
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--existing-policy', type=Path,
                        help='Preserve these reviewed decisions; assess only newly discovered events')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a new event-policy file; existing decisions are never overwritten')
    candidates = pd.read_csv(args.inventory, dtype=str, keep_default_na=False)
    preserved = (preserved_policy_rows(candidates,
        pd.read_csv(args.existing_policy, dtype=str, keep_default_na=False))
        if args.existing_policy else {})
    scored = (set(pd.read_csv(args.scored_events, dtype=str, keep_default_na=False).event_id)
              if args.scored_events else set(candidates.event_id))
    cache = Cache(args.root / 'data/raw/http', offline=args.offline, delay=1.)
    rows = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.partial.csv')
    for index, candidate in enumerate(candidates.to_dict('records')):
        eid = candidate['event_id']
        if eid in preserved:
            row = preserved[eid]
        elif eid not in scored:
            row = dict(candidate, decision='exclude', reason='No source hole scores in requested years',
                       review_method=METHOD)
        else:
            url = f'https://sports.core.api.espn.com/v2/sports/golf/leagues/pga/events/{eid}?lang=en&region=us'
            try:
                path = cache.fetch(url)
                row = assess_event(candidate, json.loads(path.read_text()), url, sha256(path))
            except (CacheError, requests.RequestException, ValueError, KeyError, TypeError) as error:
                row = dict(candidate, decision='pending', reason=f'Metadata unavailable: {error}',
                           review_method=METHOD, evidence=url)
        rows.append(row)
        pd.DataFrame(rows).to_csv(temporary, index=False)
        if (index + 1) % 20 == 0:
            print(f'Assessed {index + 1}/{len(candidates)} source events', flush=True)
    temporary.rename(args.output)
    print(pd.DataFrame(rows).decision.value_counts().to_json(), flush=True)


if __name__ == '__main__':
    main()
