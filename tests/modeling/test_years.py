"""Year selection must preserve the frozen cohort's identities and alignment."""
import json
import sys

import numpy as np
import pandas as pd
import pytest

from models.dataset import prepare_task_data, sha256
from test_history_runs import run_fixture


@pytest.fixture
def year_snapshot(tmp_path):
    source, embeddings, data = run_fixture(tmp_path)
    data['year'] = [str([2015, 2018, 2019, 2022][i % 12 // 3]) for i in range(len(data))]
    data['event_key'] = data.year + ':' + data.split
    data['event_id'] = [str(int(y) * 10 + ['train', 'validation', 'test'].index(s))
                        for y, s in zip(data.year, data.split)]
    data.to_parquet(source / 'prediction_dataset.parquet', index=False)
    data[['event_key', 'split']].drop_duplicates().to_csv(source / 'event_splits.csv', index=False)
    metadata = {'input_hashes': {name: sha256(source / name) for name in
                ['prediction_dataset.parquet', 'interviews.parquet', 'event_splits.csv']}}
    (embeddings / 'answers.json').write_text(json.dumps(metadata))
    policy = data[['event_key', 'event_id', 'year', 'split']].drop_duplicates().rename(columns={'split': 'tournament'})
    policy['exclude'] = np.where(policy.year.isin(['2019', '2022']), 'yes', 'no')
    policy_path = tmp_path / 'policy.csv'
    policy.to_csv(policy_path, index=False)
    return source, embeddings, data, policy_path


@pytest.mark.parametrize('task', ['regression', 'classification'])
def test_arbitrary_years_keep_text_labels_history_and_embedding_positions(year_snapshot, task):
    source, _, original, _ = year_snapshot
    config = dict(data=str(source), task=task, development_only=True, years=[2022, 2015, 2022])
    full, data, text, keep, y = prepare_task_data(config)
    expected = original.year.isin(['2015', '2022']) & original.split.ne('test')
    if task == 'classification':
        expected &= original.stage.eq('post')
    pd.testing.assert_frame_equal(full, original)
    pd.testing.assert_frame_equal(data, original.loc[expected].reset_index(drop=True))
    assert text.interview_id.tolist() == data.interview_id.tolist()
    np.testing.assert_array_equal(keep, expected.to_numpy())
    expected_y = (data.target < data.current_relative - 1e-9).astype(int) if task == 'classification' else data.target
    np.testing.assert_array_equal(y, expected_y)


def test_inclusive_range_and_screening_intersect(year_snapshot):
    source, _, _, policy = year_snapshot
    _, data, _, _, _ = prepare_task_data(dict(data=str(source), task='regression',
        development_only=True, start_year=2018, end_year=2019,
        tournament_filter='screened', tournament_exclusions=str(policy)))
    assert set(data.year) == {'2018'}
    assert len(data) == 6


@pytest.mark.parametrize('selection', [
    {'years': []}, {'years': '2015'}, {'years': [True]}, {'years': [2015.5]},
    {'years': ['2015']}, {'years': [2014]}, {'years': [2015], 'end_year': 2020},
    {'start_year': 2022, 'end_year': 2015}, {'start_year': '2015'},
    {'start_year': 2015, 'end_year': 2016},
])
def test_invalid_or_unavailable_years_fail_instead_of_silently_training(year_snapshot, selection):
    source, _, _, _ = year_snapshot
    with pytest.raises(ValueError, match='[Yy]ear'):
        prepare_task_data(dict(data=str(source), task='regression', **selection))


def test_year_selection_cannot_leave_training_or_validation_empty(year_snapshot):
    source, _, original, _ = year_snapshot
    original.loc[original.split.eq('validation'), 'year'] = '2020'
    original.to_parquet(source / 'prediction_dataset.parquet', index=False)
    with pytest.raises(ValueError, match='training and validation'):
        prepare_task_data(dict(data=str(source), task='regression', years=[2015]))


@pytest.mark.parametrize('flags, expected, slug', [
    ([], list(range(2015, 2026)), '2015_2025'),
    (['--years', '2022', '2015', '2022'], [2015, 2022], '2015+2022'),
    (['--years', '2018'], [2018], '2018'),
    (['--start-year', '2017', '--end-year', '2019'], [2017, 2018, 2019], '2017_2019'),
    (['--end-year', '2020'], list(range(2015, 2021)), '2015_2020'),
    (['--start-year', '2023'], [2023, 2024, 2025], '2023_2025'),
])
def test_cli_selection_replaces_config_and_names_output(flags, expected, slug):
    from models.train import build_parser, resolve_config
    config = dict(years=list(range(2015, 2026)), statistics_feature_set='current_history',
                  tournament_filter='all', output_template='outputs/runs/{years}/regression_{statistics_feature_set}_{tournament_filter}')
    args = build_parser().parse_args(['--config', 'unused.json', *flags,
                                     '--statistics-feature-set', 'current', '--tournament-filter', 'screened'])
    resolved = resolve_config(config, args)
    assert resolved['years'] == expected
    assert resolved['output'] == f'outputs/runs/{slug}/regression_current_screened'
    assert config['statistics_feature_set'] == 'current_history'


def test_nonconsecutive_and_contiguous_selections_have_distinct_output_paths():
    from models.train import build_parser, resolve_config
    config = dict(years=[2015, 2022], output_template='outputs/runs/{years}/regression')
    parser = build_parser()
    sparse = resolve_config(config, parser.parse_args(['--config', 'unused']))
    contiguous = resolve_config(config, parser.parse_args(['--config', 'unused', '--start-year', '2015', '--end-year', '2022']))
    assert sparse['output'] != contiguous['output']


def test_explicit_output_and_legacy_configs_remain_supported():
    from models.train import build_parser, resolve_config
    parser = build_parser()
    legacy = dict(output='outputs/runs/historical', task='regression')
    assert resolve_config(legacy, parser.parse_args(['--config', 'unused'])) == legacy
    result = resolve_config(dict(years=[2018], output_template='generated/{years}'),
                            parser.parse_args(['--config', 'unused', '--output', 'custom/run']))
    assert result['output'] == 'custom/run'


@pytest.mark.parametrize('flags', [
    ['--years', '2018', '--start-year', '2015'],
    ['--years', '2018', '--end-year', '2025'],
    ['--years'], ['--years', '2018.5'],
])
def test_conflicting_or_malformed_cli_selections_are_rejected(flags):
    from models.train import build_parser, resolve_config
    with pytest.raises((ValueError, SystemExit)):
        resolve_config({}, build_parser().parse_args(['--config', 'unused', *flags]))


@pytest.mark.parametrize('kind', ['linear', 'attention'])
@pytest.mark.parametrize('task', ['regression', 'classification'])
def test_real_filtered_cli_runs_save_correct_audit_without_test_rows(year_snapshot, tmp_path, monkeypatch, kind, task):
    from models.train import main
    source, embeddings, original, policy = year_snapshot
    output = tmp_path / 'run'
    config = dict(data=str(source), embeddings=str(embeddings), output=str(output), kind=kind,
        task=task, development_only=True, statistics_feature_set='current_history',
        models=['statistics', 'combined_bert_answers'], alphas=[1.], Cs=[1.],
        representation='answers', pooling=['mean_pool', 'attention'], seeds=[42], threads=1,
        architecture={'width': 8, 'layers': 1, 'heads': 2, 'dropout': .1},
        training={'batch_size': 8, 'max_epochs': 1, 'patience': 1})
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(config))
    monkeypatch.setattr(sys, 'argv', ['train', '--config', str(path), '--years', '2015', '2022',
        '--tournament-filter', 'screened', '--tournament-exclusions', str(policy)])
    main()
    predictions = pd.read_csv(output / 'predictions.csv')
    expected = original.year.eq('2015') & original.split.ne('test')
    if task == 'classification':
        expected &= original.stage.eq('post')
    assert predictions.interview_id.tolist() == original.loc[expected, 'interview_id'].tolist()
    assert set(predictions.split) == {'train', 'validation'}
    config = json.loads((output / 'config.json').read_text())
    assert config['years'] == [2015, 2022]
    assert config['year_selection']['examples_retained'] == int(expected.sum())
    assert config['year_selection']['events_retained'] == 2
    audit = pd.read_csv(output / 'year_selection.csv')
    assert set(audit.loc[audit.selected_by_year, 'year']) == {2015, 2022}
    assert audit.loc[audit.split.eq('test'), 'included_examples'].sum() == 0
    assert audit.included_examples.sum() == len(predictions)
    assert config['year_selection_sha256'] == sha256(output / 'year_selection.csv')
    with pytest.raises(ValueError, match='never overwritten'):
        main()
