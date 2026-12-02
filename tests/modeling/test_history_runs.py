"""Run real models while keeping development outputs free of test rows."""
import json
import pickle
import sys

import numpy as np
import pandas as pd
import pytest

from models.dataset import prepare_task_data, sha256


def run_fixture(tmp_path):
    source = tmp_path / 'snapshot'; source.mkdir()
    rows, texts = [], []
    for split in ['train', 'validation', 'test']:
        for i in range(12):
            iid = f'{split}_{i}' if split != 'test' else f'HELDOUT_SENTINEL_{i}'
            pre = i % 4 == 0
            current = np.nan if pre else float(i % 3 - 1)
            target = (-1. if i % 2 else 1.) + (current if not pre else 0)
            rows.append(dict(interview_id=iid, event_key=split, event_id=split,
                player_id=str(i), year='2015', stage='pre' if pre else 'post',
                current_round=0 if pre else 1, current_relative=current, tournament_average=current,
                target=target if split != 'test' else 123456., target_strokes=72.,
                target_field_mean=70., split=split, history_mean_8=i*.1,
                history_mean_50=i*.05, history_std_50=2., history_n_rounds=50,
                history_missing=0, history_std_missing=0))
            texts.append(dict(interview_id=iid, segments=[{'answer': 'A good day', 'question': 'How?'}]))
    data = pd.DataFrame(rows)
    data.to_parquet(source/'prediction_dataset.parquet', index=False)
    pd.DataFrame(texts).to_parquet(source/'interviews.parquet', index=False)
    pd.DataFrame({'event_key':['train','validation','test'], 'split':['train','validation','test']}).to_csv(source/'event_splits.csv',index=False)
    (source/'manifest.json').write_text('{}')
    embeddings = tmp_path/'embeddings'; embeddings.mkdir()
    vectors = np.random.default_rng(42).normal(size=(len(data), 384)).astype(np.float32)
    np.savez(embeddings/'answers.npz', ids=data.interview_id.to_numpy(dtype=str),
             vectors=vectors, offsets=np.arange(len(data)+1), mean_vectors=vectors)
    metadata = {'input_hashes': {name:sha256(source/name) for name in
                  ['prediction_dataset.parquet', 'interviews.parquet','event_splits.csv']}}
    (embeddings/'answers.json').write_text(json.dumps(metadata))
    return source, embeddings, data


@pytest.mark.parametrize('task', ['regression','classification'])
def test_development_task_mask_preserves_full_embedding_positions(tmp_path, task):
    source, _, original = run_fixture(tmp_path)
    full, data, text, keep, y = prepare_task_data(dict(data=str(source),task=task,development_only=True))
    expected = original.split.ne('test') & (original.stage.eq('post') if task == 'classification' else True)
    assert data.interview_id.tolist() == original.loc[expected,'interview_id'].tolist()
    assert text.interview_id.tolist() == data.interview_id.tolist()
    np.testing.assert_array_equal(keep, expected.to_numpy())
    assert len(full) == 36 and len(y) == expected.sum()


@pytest.mark.parametrize('task', ['regression','classification'])
def test_real_development_run_has_no_test_outputs_and_uses_history(tmp_path, monkeypatch, capsys, task):
    from models.train import main
    source, embeddings, data = run_fixture(tmp_path)
    output = tmp_path/'run'
    config = dict(data=str(source),embeddings=str(embeddings),output=str(output),kind='linear',
        task=task, development_only=True,statistics_feature_set='current_history',
        models=['statistics','combined_bert_answers'],alphas=[1.],Cs=[1.])
    path=tmp_path/'config.json';path.write_text(json.dumps(config))
    monkeypatch.setattr(sys,'argv',['train','--config',str(path)])
    main()
    predictions = pd.read_csv(output/'predictions.csv')
    assert set(predictions.split) == {'train','validation'}
    assert not predictions.interview_id.str.contains('HELDOUT_SENTINEL').any()
    assert not predictions.label.eq(123456.).any()
    metadata = json.loads((output/'metadata.json').read_text())
    assert all(set(values) == {'train','validation'} for values in metadata['metrics'].values())
    if task == 'classification': assert set(metadata['class_balance']) == {'train','validation'}
    report = (output/'REPORT.md').read_text()
    assert 'Validation metrics' in report and 'Test metrics' not in report
    printed = capsys.readouterr().out
    assert 'HELDOUT_SENTINEL' not in printed and '123456' not in printed
    with (output/'models.pkl').open('rb') as stream: fitted=pickle.load(stream)
    names=fitted['transforms']['statistics'].get_feature_names_out()
    assert any('history_mean_8' in name for name in names)
    assert not any('target' in name for name in names)


@pytest.mark.parametrize('task', ['regression','classification'])
def test_changing_test_labels_does_not_change_development_fit(tmp_path, task):
    from models.train import train_linear
    source, _, _ = run_fixture(tmp_path)
    config=dict(data=str(source),task=task,models=['statistics'],development_only=True,
                statistics_feature_set='current_history',alphas=[.1,1.],Cs=[.1,1.])
    a,b=tmp_path/'a',tmp_path/'b';a.mkdir();b.mkdir()
    train_linear(config,a)
    data=pd.read_parquet(source/'prediction_dataset.parquet')
    data.loc[data.split.eq('test'),'target']=-999999.
    data.to_parquet(source/'prediction_dataset.parquet',index=False)
    train_linear(config,b)
    pd.testing.assert_frame_equal(pd.read_csv(a/'predictions.csv'),pd.read_csv(b/'predictions.csv'))
    assert json.loads((a/'metadata.json').read_text())['tuning']==json.loads((b/'metadata.json').read_text())['tuning']


def test_legacy_task_data_keeps_test_rows(tmp_path):
    source,_,_=run_fixture(tmp_path)
    _,data,_,_,_=prepare_task_data(dict(data=str(source),task='regression'))
    assert set(data.split)=={'train','validation','test'}


@pytest.mark.parametrize('task', ['regression', 'classification'])
def test_attention_development_run_supports_history_without_test_outputs(
        tmp_path, monkeypatch, capsys, task):
    from models.train import main
    source, embeddings, _ = run_fixture(tmp_path)
    output = tmp_path / 'attention_run'
    config = dict(data=str(source), embeddings=str(embeddings), output=str(output),
                  kind='attention', task=task, representation='answers',
                  pooling=['mean_pool', 'attention'], seeds=[42],
                  development_only=True, statistics_feature_set='current_history',
                  architecture={'width': 8, 'layers': 1, 'heads': 2, 'dropout': 0.1},
                  training={'batch_size': 8, 'max_epochs': 1, 'patience': 1, 'threads': 1})
    path=tmp_path/'config.json';path.write_text(json.dumps(config))
    monkeypatch.setattr(sys,'argv',['train','--config',str(path)])
    main()
    predictions = pd.read_csv(output / 'predictions.csv')
    assert set(predictions.split) == {'train', 'validation'}
    assert not predictions.interview_id.str.contains('HELDOUT_SENTINEL').any()
    assert not predictions.label.eq(123456.).any()
    metadata = json.loads((output / 'metadata.json').read_text())
    assert all(set(values) == {'train', 'validation'}
               for values in metadata['metrics'].values())
    if task == 'classification':
        assert set(metadata['class_balance']) == {'train', 'validation'}
    with (output / 'models.pkl').open('rb') as stream:
        fitted = pickle.load(stream)
    names = fitted['transform'].get_feature_names_out()
    assert any('history_mean_8' in name for name in names)
    report = (output / 'REPORT.md').read_text()
    assert 'Validation metrics' in report and 'Test metrics' not in report
    assert 'HELDOUT_SENTINEL' not in capsys.readouterr().out


def test_manifested_snapshot_detects_modified_numeric_features(tmp_path):
    from models.dataset import load_snapshot
    source,_,_=run_fixture(tmp_path)
    name='prediction_dataset.parquet'
    (source/'manifest.json').write_text(json.dumps({'files':{name:sha256(source/name)}}))
    data=pd.read_parquet(source/name);data['history_mean_8']=9999.
    data.to_parquet(source/name,index=False)
    with pytest.raises(ValueError,match='hash|changed'):
        load_snapshot(source)
