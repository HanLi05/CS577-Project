"""Proposal experiment 7 (within-event-round language shuffle) and neural device selection."""
import json
import sys

import numpy as np
import pandas as pd
import pytest

from tests.modeling.test_history_runs import run_fixture


def frame():
    return pd.DataFrame(dict(
        event_key=['a'] * 5 + ['b'] * 3 + ['c'],
        current_round=[1, 1, 1, 2, 2, 0, 0, 1, 3],
        split=['train'] * 5 + ['validation'] * 3 + ['train']))


def test_event_round_order_is_a_within_group_derangement():
    from models.train import event_round_order
    data = frame()
    order, summary = event_round_order(data, seed=7)
    assert sorted(order) == list(range(len(data)))
    keys = list(zip(data.event_key, data.current_round))
    assert all(keys[i] == keys[j] for i, j in enumerate(order))
    assert (data.split.to_numpy()[order] == data.split.to_numpy()).all()
    sizes = data.groupby(['event_key', 'current_round']).size()
    shuffled = data.set_index(['event_key', 'current_round']).index.map(sizes).to_numpy() > 1
    assert (order[shuffled] != np.flatnonzero(shuffled)).all()
    assert (order[~shuffled] == np.flatnonzero(~shuffled)).all()
    assert summary == dict(scope='event_round', seed=7, groups=5, singleton_groups=2,
                           rows_reassigned=7, rows=9)
    again, _ = event_round_order(data, seed=7)
    np.testing.assert_array_equal(order, again)


def test_shuffle_settings_accept_legacy_flag_and_reject_conflicts():
    from models.train import shuffle_settings
    assert shuffle_settings({}) == ('none', 42)
    assert shuffle_settings(dict(shuffle_training_text=True, shuffle_seed=3)) == ('training', 3)
    assert shuffle_settings(dict(shuffle_scope='event_round')) == ('event_round', 42)
    with pytest.raises(ValueError):
        shuffle_settings(dict(shuffle_training_text=True, shuffle_scope='event_round'))
    with pytest.raises(ValueError):
        shuffle_settings(dict(shuffle_scope='players'))


def test_cli_shuffle_options_get_their_own_output_directory():
    from models.train import build_parser, resolve_config
    parser = build_parser()
    base = dict(years=[2015], output_template='runs/{years}/regression_{tournament_filter}')
    plain = resolve_config(base, parser.parse_args(['--config', 'x']))
    shuffled = resolve_config(base, parser.parse_args(
        ['--config', 'x', '--shuffle-scope', 'event_round', '--shuffle-seed', '5']))
    assert plain['output'] == 'runs/2015/regression_all'
    assert shuffled['output'] == 'runs/2015/regression_all_shuffle_event_round_s5'
    assert shuffled['shuffle_scope'] == 'event_round' and shuffled['shuffle_seed'] == 5
    legacy = resolve_config(dict(base, shuffle_training_text=True),
                            parser.parse_args(['--config', 'x', '--shuffle-scope', 'event_round']))
    assert 'shuffle_training_text' not in legacy
    with pytest.raises(ValueError, match='requires a shuffle scope'):
        resolve_config(base, parser.parse_args(['--config', 'x', '--shuffle-seed', '5']))


def _run(tmp_path, monkeypatch, name, config, *flags):
    from models.train import main
    path = tmp_path / f'{name}.json'
    path.write_text(json.dumps(dict(config, output=str(tmp_path / name))))
    monkeypatch.setattr(sys, 'argv', ['train', '--config', str(path), *flags])
    main()
    return (pd.read_csv(tmp_path / name / 'predictions.csv'),
            json.loads((tmp_path / name / 'metadata.json').read_text()),
            (tmp_path / name / 'REPORT.md').read_text())


def test_linear_event_round_shuffle_changes_language_only(tmp_path, monkeypatch):
    source, embeddings, _ = run_fixture(tmp_path)
    config = dict(data=str(source), embeddings=str(embeddings), kind='linear', task='regression',
                  development_only=True, statistics_feature_set='current_history',
                  models=['statistics', 'bert_answers', 'combined_bert_answers'], alphas=[1.])
    plain, plain_meta, _ = _run(tmp_path, monkeypatch, 'plain', config)
    shuffled, meta, report = _run(tmp_path, monkeypatch, 'shuffled', config,
                                  '--shuffle-scope', 'event_round', '--shuffle-seed', '3')
    pd.testing.assert_series_equal(plain['statistics__prediction'], shuffled['statistics__prediction'])
    pd.testing.assert_series_equal(plain['label'], shuffled['label'])
    assert not np.allclose(plain['bert_answers__prediction'], shuffled['bert_answers__prediction'])
    assert plain_meta['language_shuffle'] is None
    assert meta['language_shuffle']['scope'] == 'event_round'
    assert meta['language_shuffle']['rows_reassigned'] == len(shuffled)
    assert 'Language shuffle control (event_round, seed 3)' in report
    assert set(shuffled.split) == {'train', 'validation'}


def test_attention_event_round_shuffle_runs_on_cpu(tmp_path, monkeypatch):
    pytest.importorskip('torch')
    source, embeddings, _ = run_fixture(tmp_path)
    config = dict(data=str(source), embeddings=str(embeddings), kind='attention', task='regression',
                  representation='answers', pooling=['mean_pool'], seeds=[42], development_only=True,
                  statistics_feature_set='current_history',
                  architecture={'width': 8, 'layers': 1, 'heads': 2, 'dropout': 0.1},
                  training={'batch_size': 8, 'max_epochs': 1, 'patience': 1, 'threads': 1})
    predictions, meta, report = _run(tmp_path, monkeypatch, 'attention', config,
                                     '--shuffle-scope', 'event_round', '--device', 'cpu')
    assert meta['language_shuffle']['scope'] == 'event_round'
    assert meta['hardware']['device'] == 'cpu'
    assert set(predictions.split) == {'train', 'validation'}
    assert 'Language shuffle control' in report


def test_device_resolution(monkeypatch):
    torch = pytest.importorskip('torch')
    from models.device import resolve_device
    assert resolve_device('cpu').type == 'cpu'
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    assert resolve_device('auto').type == 'cpu'
    with pytest.raises(ValueError, match='CUDA'):
        resolve_device('cuda')
    with pytest.raises(ValueError):
        resolve_device('mps')
