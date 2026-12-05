"""Hand-calculated history, temporal boundaries, and snapshot preservation."""
import math
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def policy(event_id, start, end):
    return dict(event_id=event_id, tournament=event_id, start_date=start, completion_date=end,
                decision='include', format_status='individual_stroke_play',
                course_status='same_course_per_round', date_status='verified',
                evidence='https://example.org/final', reason='')


def history_inputs():
    examples = pd.DataFrame([dict(interview_id='i', event_key='c-key', event_id='c', player_id='p')])
    text = examples.assign(interview_date='2014-02-02')
    events = pd.DataFrame([policy('a', '2014-01-02', '2014-01-05'),
                           policy('b', '2014-01-09', '2014-01-12'),
                           policy('c', '2014-02-01', '2014-02-04')])
    rounds = pd.DataFrame([dict(event_id='a', player_id='p', round=1,
                               relative_score=-2., completion_date='2014-01-05'),
                          dict(event_id='b', player_id='p', round=1,
                               relative_score=2., completion_date='2014-01-12')])
    splits = pd.DataFrame([dict(event_key='c-key', split='train')])
    return examples, text, events, rounds, splits


def test_hand_calculated_mean_variance_count_and_provenance():
    from models.history import history_features
    data, evidence = history_features(*history_inputs())
    row = data.iloc[0]
    assert row.history_mean_8 == row.history_mean_50 == 0
    assert row.history_std_50 == pytest.approx(math.sqrt(8))
    assert row.history_n_rounds == 2 and row.history_missing == row.history_std_missing == 0
    assert evidence.event_id.tolist() == ['a', 'b']
    assert evidence.history_cutoff.tolist() == ['2014-02-01'] * 2


def test_windows_take_latest_eight_and_fifty_rounds():
    from models.history import history_features
    examples, text, events, _, splits = history_inputs()
    records, policies = [], []
    for i in range(60):
        eid = f'old{i // 4}'
        day = (pd.Timestamp('2013-01-01') + pd.Timedelta(days=i // 4 * 7)).date().isoformat()
        records.append(dict(event_id=eid, player_id='p', round=i % 4 + 1,
                            relative_score=float(i), completion_date=day))
        if i % 4 == 0:
            policies.append(policy(eid, day, day))
    events = pd.concat([events, pd.DataFrame(policies)], ignore_index=True)
    result, evidence = history_features(examples, text, events, pd.DataFrame(records), splits)
    assert result.iloc[0].history_mean_8 == 55.5
    assert result.iloc[0].history_mean_50 == 34.5
    assert result.iloc[0].history_std_50 == pytest.approx(math.sqrt(212.5))
    assert result.iloc[0].history_n_rounds == 60
    assert evidence.in_last_8.sum() == 8 and evidence.in_last_50.sum() == 50


@pytest.mark.parametrize('count', [0, 1])
def test_short_history_preserves_rows_and_missing_values(count):
    from models.history import history_features
    examples, text, events, rounds, splits = history_inputs()
    result, _ = history_features(examples, text, events, rounds.iloc[:count], splits)
    row = result.iloc[0]
    assert result.interview_id.tolist() == ['i'] and row.history_n_rounds == count
    assert np.isnan(row.history_std_50) and row.history_std_missing == 1
    assert row.history_missing == int(count == 0)
    if count:
        assert row.history_mean_8 == -2.
    else:
        assert np.isnan(row.history_mean_8) and np.isnan(row.history_mean_50)


def test_strict_cutoff_and_pre_interview_date():
    from models.history import history_features
    examples, text, events, rounds, splits = history_inputs()
    text['interview_date'] = '2014-01-12'
    result, _ = history_features(examples, text, events, rounds, splits)
    assert result.iloc[0].history_n_rounds == 1
    assert result.iloc[0].history_mean_8 == -2.


def test_current_and_future_scores_cannot_change_past_history():
    from models.history import history_features
    examples, text, events, rounds, splits = history_inputs()
    before, _ = history_features(examples, text, events, rounds, splits)
    extra = pd.DataFrame([dict(event_id='c', player_id='p', round=1,
                               relative_score=1000., completion_date='2014-02-04')])
    after, _ = history_features(examples, text, events, pd.concat([rounds, extra]), splits)
    pd.testing.assert_frame_equal(before, after)
    text['interview_date'] = '2014-02-03'
    later, _ = history_features(examples, text, events, pd.concat([rounds, extra]), splits)
    pd.testing.assert_frame_equal(before, later)


@pytest.mark.parametrize('heldout_split', ['validation', 'test'])
def test_heldout_scores_cannot_enter_later_training_history(heldout_split):
    from models.history import history_features
    examples, text, events, rounds, splits = history_inputs()
    text = pd.concat([text, pd.DataFrame([dict(interview_id='heldout', event_key='a-key',
          event_id='a', player_id='p', interview_date='2014-01-02')])], ignore_index=True)
    splits = pd.concat([splits, pd.DataFrame([dict(event_key='a-key', split=heldout_split)])])
    before, evidence = history_features(examples, text, events, rounds, splits)
    changed = rounds.copy(); changed.loc[changed.event_id.eq('a'), 'relative_score'] = 9000
    after, _ = history_features(examples, text, events, changed, splits)
    pd.testing.assert_frame_equal(before, after)
    assert before.iloc[0].history_mean_8 == 2. and evidence.event_id.tolist() == ['b']


def test_order_and_player_identity_are_preserved():
    from models.history import history_features
    examples, text, events, rounds, splits = history_inputs()
    other = examples.assign(interview_id='earlier_id', player_id='q')
    examples = pd.concat([other, examples], ignore_index=True)
    text = pd.concat([text, other.assign(interview_date='2014-02-02')], ignore_index=True)
    result, _ = history_features(examples, text, events, rounds, splits)
    assert result.interview_id.tolist() == ['earlier_id', 'i']
    assert result.history_n_rounds.tolist() == [0, 2]


def test_ambiguous_source_order_is_rejected():
    from models.history import history_features
    examples, text, events, rounds, splits = history_inputs()
    events.loc[events.event_id.eq('a'), 'completion_date'] = '2014-01-12'
    rounds['completion_date'] = '2014-01-12'
    with pytest.raises(ValueError, match='Ambiguous.*completion'):
        history_features(examples, text, events, rounds, splits)


def test_duplicate_rounds_or_unmapped_split_events_are_rejected():
    from models.history import history_features
    examples, text, events, rounds, splits = history_inputs()
    with pytest.raises(ValueError, match='Duplicate.*round'):
        history_features(examples, text, events, pd.concat([rounds, rounds.iloc[:1]]), splits)
    splits = pd.concat([splits, pd.DataFrame([dict(event_key='unknown', split='test')])])
    with pytest.raises(ValueError, match='split.*event|event.*split'):
        history_features(examples, text, events, rounds, splits)


def test_missing_interview_or_mismatched_identity_is_rejected():
    from models.history import history_features
    examples, text, events, rounds, splits = history_inputs()
    with pytest.raises(ValueError, match='interview'):
        history_features(examples, text.iloc[:0], events, rounds, splits)
    text['player_id'] = 'wrong'
    with pytest.raises(ValueError, match='identity'):
        history_features(examples, text, events, rounds, splits)


def snapshot_fixture(tmp_path):
    from models.dataset import sha256
    examples, text, events, rounds, _ = history_inputs()
    source, corpus = tmp_path / 'source', tmp_path / 'corpus'
    source.mkdir(); corpus.mkdir()
    data, interviews, split_rows = [], [], []
    for eid, split in [('c', 'train'), ('d', 'validation'), ('e', 'test')]:
        data.append(dict(interview_id=eid, event_key=eid+'-key', event_id=eid, player_id='p',
                         year='2014', stage='post', current_round=1, current_relative=-1.,
                         tournament_average=-1., target=2., target_strokes=72.,
                         target_field_mean=70., split=split))
        interviews.append(dict(interview_id=eid, event_key=eid+'-key', event_id=eid,
            player_id='p', interview_date='2014-02-02', segments=[dict(answer='Good day', question='How?')]))
        split_rows.append(dict(event_key=eid+'-key', split=split))
    data = pd.DataFrame(data)
    data.to_parquet(source/'prediction_dataset.parquet', index=False)
    pd.DataFrame(interviews).to_parquet(source/'interviews.parquet', index=False)
    pd.DataFrame(split_rows).to_csv(source/'event_splits.csv', index=False)
    pd.DataFrame({'strokes': [72]}).to_parquet(source/'scores.parquet', index=False)
    (source/'exclusions.csv').write_text('interview_id,reason\n')
    (source/'manifest.json').write_text(json.dumps({'seed':42, 'inputs':{}, 'timing':'assumed'}))
    events = pd.concat([events, pd.DataFrame([policy(e, '2014-02-01','2014-02-04')
                                            for e in ['d', 'e']])], ignore_index=True)
    events.to_csv(corpus/'events.csv', index=False)
    rounds.to_parquet(corpus/'history_rounds.parquet', index=False)
    (corpus/'manifest.json').write_text(json.dumps({'files': {p.name:sha256(p)
        for p in corpus.iterdir()}, 'sources':{'fixture':'hand calculated'}}))
    return source, corpus, data


def test_snapshot_enrichment_preserves_original_columns_splits_and_sources(tmp_path):
    from models.history import extend_snapshot, FEATURE_COLUMNS
    from models.dataset import sha256
    source, corpus, data = snapshot_fixture(tmp_path)
    before = {p.name:sha256(p) for p in source.iterdir()}
    output = tmp_path/'enriched'
    manifest = extend_snapshot(source, corpus, output)
    result = pd.read_parquet(output/'prediction_dataset.parquet')
    pd.testing.assert_frame_equal(result[data.columns], data)
    assert set(FEATURE_COLUMNS).issubset(result.columns)
    assert result.history_n_rounds.tolist() == [2, 2, 2]
    assert {p.name:sha256(p) for p in source.iterdir()} == before
    for name in ['event_splits.csv','scores.parquet','interviews.parquet','exclusions.csv']:
        assert sha256(output/name) == before[name]
    assert manifest['parent_snapshot_hashes'] == before
    assert manifest['history_manifest_sha256'] == sha256(corpus/'manifest.json')
    with pytest.raises(ValueError, match='new.*directory|exists'):
        extend_snapshot(source, corpus, output)


def test_changed_history_is_rejected_and_output_is_not_created(tmp_path):
    from models.history import extend_snapshot
    source, corpus, _ = snapshot_fixture(tmp_path)
    with (corpus/'events.csv').open('a') as stream:
        stream.write('\n')
    with pytest.raises(ValueError, match='hash|changed'):
        extend_snapshot(source, corpus, tmp_path/'enriched')
    assert not (tmp_path/'enriched').exists()


def test_missing_current_event_date_rejects_snapshot(tmp_path):
    from models.history import extend_snapshot
    from models.dataset import sha256
    source, corpus, _ = snapshot_fixture(tmp_path)
    events = pd.read_csv(corpus/'events.csv', keep_default_na=False)
    events = events[events.event_id.ne('c')]
    events.to_csv(corpus/'events.csv', index=False)
    manifest = json.loads((corpus/'manifest.json').read_text())
    manifest['files']['events.csv'] = sha256(corpus/'events.csv')
    (corpus/'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='current-event'):
        extend_snapshot(source, corpus, tmp_path/'enriched')


def test_enriched_snapshot_does_not_accept_old_embedding_hashes(tmp_path):
    from models.history import extend_snapshot
    from models.features import load_embeddings
    from models.dataset import sha256
    source, corpus, _ = snapshot_fixture(tmp_path)
    output = tmp_path/'enriched'; extend_snapshot(source, corpus, output)
    embeddings = tmp_path/'embeddings'; embeddings.mkdir()
    (embeddings/'answers.json').write_text(json.dumps({'input_hashes': {
        name: sha256(source/name) for name in ['prediction_dataset.parquet', 'interviews.parquet', 'event_splits.csv']}}))
    with pytest.raises(ValueError, match='Embedding input changed'):
        load_embeddings(embeddings, 'answers', pd.read_parquet(output/'prediction_dataset.parquet'), output)


def test_snapshot_audit_includes_players_without_prior_rounds(tmp_path):
    from models.history import extend_snapshot
    source, corpus, data = snapshot_fixture(tmp_path)
    data.loc[data.interview_id.eq('d'), 'player_id'] = 'new-player'
    data.to_parquet(source/'prediction_dataset.parquet', index=False)
    interviews = pd.read_parquet(source/'interviews.parquet')
    interviews.loc[interviews.interview_id.eq('d'), 'player_id'] = 'new-player'
    interviews.to_parquet(source/'interviews.parquet', index=False)
    output = tmp_path/'enriched'
    manifest = extend_snapshot(source, corpus, output)
    assert (output/'history_example_audit.parquet').is_file()
    audit = pd.read_parquet(output/'history_example_audit.parquet')
    assert audit.interview_id.tolist() == data.interview_id.tolist()
    assert audit.history_cutoff.tolist() == ['2014-02-01'] * 3
    assert audit.history_n_rounds.tolist() == [2, 0, 2]
    assert audit.history_latest_completion_date.iloc[0] == '2014-01-12'
    assert pd.isna(audit.history_latest_completion_date.iloc[1])
    assert 'history_example_audit.parquet' in manifest['files']


@pytest.mark.parametrize('missing', ['prediction_dataset.parquet', 'interviews.parquet',
    'scores.parquet', 'event_splits.csv', 'manifest.json'])
def test_incomplete_parent_snapshot_cannot_be_enriched(tmp_path, missing):
    from models.history import extend_snapshot
    source, corpus, _ = snapshot_fixture(tmp_path)
    (source/missing).unlink()
    output = tmp_path/'enriched'
    with pytest.raises(ValueError, match='Missing required.*snapshot'):
        extend_snapshot(source, corpus, output)
    assert not output.exists()


def test_parent_hashes_are_frozen_before_features_are_calculated(tmp_path, monkeypatch):
    from models import history
    source, corpus, _ = snapshot_fixture(tmp_path)
    calculate = history.history_features

    def change_parent_after_read(*args):
        result = calculate(*args)
        data = pd.read_parquet(source/'prediction_dataset.parquet')
        data['target'] = 999.
        data.to_parquet(source/'prediction_dataset.parquet', index=False)
        return result

    monkeypatch.setattr(history, 'history_features', change_parent_after_read)
    with pytest.raises(ValueError, match='Source snapshot.*changed'):
        history.extend_snapshot(source, corpus, tmp_path/'enriched')
    assert not (tmp_path/'enriched').exists()


@pytest.mark.parametrize('changed', ['events.csv', 'history_rounds.parquet', 'manifest.json'])
def test_history_input_changes_during_enrichment_reject_publication(tmp_path, monkeypatch, changed):
    from models import history
    source, corpus, _ = snapshot_fixture(tmp_path)
    calculate = history.history_features

    def change_history_after_read(*args):
        result = calculate(*args)
        with (corpus/changed).open('ab') as stream:
            stream.write(b'\n')
        return result

    monkeypatch.setattr(history, 'history_features', change_history_after_read)
    with pytest.raises(ValueError, match='History.*changed'):
        history.extend_snapshot(source, corpus, tmp_path/'enriched')
    assert not (tmp_path/'enriched').exists()


@pytest.mark.parametrize('changed', ['scores.parquet', 'history_events.csv', 'history_rounds.parquet'])
def test_copied_inputs_must_match_frozen_hashes(tmp_path, monkeypatch, changed):
    from models import history
    source, corpus, _ = snapshot_fixture(tmp_path)
    copy = history.shutil.copy2

    def change_copy(src, dest):
        result = copy(src, dest)
        if Path(dest).name == changed:
            with Path(dest).open('ab') as stream:
                stream.write(b'\n')
        return result

    monkeypatch.setattr(history.shutil, 'copy2', change_copy)
    with pytest.raises(ValueError, match='Copied.*changed'):
        history.extend_snapshot(source, corpus, tmp_path/'enriched')
    assert not (tmp_path/'enriched').exists()


def test_hsbc_2018_cutoff_uses_verified_local_start_date():
    from models.history import history_features
    # Official PGA TOUR dates are Oct 25–28, despite the provider's Oct 24 start:
    # https://www.pgatour.com/tournaments/2019/world-golf-championships-hsbc-champions/R2019489
    saved = pd.read_csv(Path(__file__).parents[2]/'data/decisions/history_events.csv',
                        dtype=str, keep_default_na=False)
    current = saved.loc[saved.event_id.eq('401056502')]
    events = pd.concat([current, pd.DataFrame([policy('prior', '2018-10-20', '2018-10-24')])])
    examples = pd.DataFrame([dict(interview_id='hsbc', event_key='hsbc-key',
                                  event_id='401056502', player_id='p')])
    interviews = examples.assign(interview_date='2018-10-26')
    rounds = pd.DataFrame([dict(event_id='prior', player_id='p', round=1,
                               relative_score=-2., completion_date='2018-10-24')])
    splits = pd.DataFrame([dict(event_key='hsbc-key', split='train')])
    result, evidence = history_features(examples, interviews, events, rounds, splits)
    assert result.history_n_rounds.tolist() == [1]
    assert evidence.history_cutoff.tolist() == ['2018-10-25']
