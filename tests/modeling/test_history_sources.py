"""History must cover full fields and reject unsupported source evidence."""
import hashlib
import json

import pandas as pd
import pytest


def event(event_id='e', **changes):
    return dict(event_id=event_id, tournament='Example Open', start_date='2014-01-02',
                completion_date='2014-01-05', decision='include',
                format_status='individual_stroke_play', course_status='same_course_per_round',
                date_status='verified', evidence='https://example.org/final', reason='', **changes)


def holes(event_id='e', totals=(68, 72), year=2014):
    records = []
    for player, total in zip(['p', 'q'], totals):
        base, extra = divmod(total, 18)
        records.extend(dict(tournament_id=event_id, player_id=player, player_name=player,
                            round=1, hole=h, score=base + (h <= extra), par=4, year=year)
                       for h in range(1, 19))
    return pd.DataFrame(records)


def test_field_mean_uses_every_complete_golfer():
    from models.history_sources import build_history_rounds
    result, audit = build_history_rounds(holes(), pd.DataFrame([event()]))
    assert result.player_id.tolist() == ['p', 'q']
    assert result.field_mean.tolist() == [70., 70.]
    assert result.relative_score.tolist() == [-2., 2.]
    assert result.field_size.tolist() == [2, 2]
    assert audit.empty


def test_identical_cross_year_records_are_deduplicated():
    from models.history_sources import build_history_rounds
    raw = pd.concat([holes(), holes(year=2015)], ignore_index=True)
    result, _ = build_history_rounds(raw, pd.DataFrame([event()]))
    assert len(result) == 2 and result.strokes.tolist() == [68, 72]


def test_conflicting_cross_year_scores_raise():
    from models.history_sources import build_history_rounds
    with pytest.raises(ValueError, match='Conflicting.*hole'):
        build_history_rounds(pd.concat([holes(), holes(totals=(69, 72), year=2015)]),
                             pd.DataFrame([event()]))


def test_incomplete_round_does_not_pollute_field_mean():
    from models.history_sources import build_history_rounds
    raw = holes()
    third = raw[raw.player_id.eq('p')].iloc[:17].assign(player_id='r', player_name='r', score=9)
    result, audit = build_history_rounds(pd.concat([raw, third]), pd.DataFrame([event()]))
    assert result.field_mean.tolist() == [70., 70.]
    assert 'incomplete_round' in set(audit.reason)


def test_one_complete_player_is_not_a_reference_field():
    from models.history_sources import build_history_rounds
    raw = holes().query("player_id == 'p'")
    result, audit = build_history_rounds(raw, pd.DataFrame([event()]))
    assert result.empty and 'insufficient_field' in set(audit.reason)


@pytest.mark.parametrize('column,value', [('decision', 'pending'), ('decision', 'exclude'),
    ('format_status', 'stableford'), ('course_status', 'multi_course'),
    ('date_status', 'schedule_assumed'), ('evidence', '')])
def test_uncertain_or_unsupported_events_are_not_history(column, value):
    from models.history_sources import build_history_rounds
    policy = event(); policy[column] = value
    result, audit = build_history_rounds(holes(), pd.DataFrame([policy]))
    assert result.empty and len(audit) >= 1


def test_invalid_or_duplicate_event_policy_raises():
    from models.history_sources import build_history_rounds
    with pytest.raises(ValueError, match='Duplicate.*event'):
        build_history_rounds(holes(), pd.DataFrame([event(), event()]))
    policy = event(); policy['completion_date'] = '2014-01-01'
    with pytest.raises(ValueError, match='completion'):
        build_history_rounds(holes(), pd.DataFrame([policy]))


def test_inventory_keeps_unreviewed_events_pending():
    from models.history_sources import event_inventory
    schedules = pd.DataFrame([dict(event_id='e', tournament_name='Example Open',
                                   start_date='2014-01-02', end_date='2014-01-05')])
    result = event_inventory(schedules)
    assert result.decision.tolist() == ['pending']
    assert result.completion_date.tolist() == ['']
    assert result.scheduled_end_date.tolist() == ['2014-01-05']


def test_annual_loader_uses_verified_local_cache(tmp_path):
    from models.history_sources import load_annual_scores
    from golf_matching.sources import RELEASES
    cache = tmp_path / 'data/raw/http'; cache.mkdir(parents=True)
    assets = []

    def cached(url, content):
        path = cache / (hashlib.sha256(url.encode()).hexdigest() + '.bin')
        path.write_bytes(content)
        path.with_suffix('.json').write_text(json.dumps(dict(url=url, status=200,
            sha256=hashlib.sha256(content).hexdigest())))

    schedule = pd.DataFrame([dict(event_id='e', tournament_name='Example Open',
                                  start_date='2014-01-02', end_date='2014-01-05')])
    for kind, frame in [('holes', holes()), ('schedule', schedule)]:
        name = f'{kind}_2014.parquet'; url = f'https://example.org/{name}'
        assets.append(dict(name=name, browser_download_url=url))
        cached(url, frame.to_parquet(index=False))
    cached(RELEASES, json.dumps([dict(assets=assets)]).encode())
    raw, events, metadata = load_annual_scores(tmp_path, [2014], offline=True)
    assert len(raw) == 36 and events.event_id.tolist() == ['e']
    assert set(metadata['assets']) == {'holes_2014.parquet', 'schedule_2014.parquet'}
    assert all(len(v['sha256']) == 64 for v in metadata['assets'].values())
