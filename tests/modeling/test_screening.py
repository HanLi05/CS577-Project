"""Event screening must preserve identities and isolate excluded observations."""
import json
import pickle
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from models.dataset import prepare_task_data, sha256


def screening_fixture(tmp_path):
    source=tmp_path/'snapshot'; source.mkdir()
    rows, interviews, events, splits=[],[],[],[]
    for group, split in enumerate(['train','validation','test'], 1):
        for drop in [False, True]:
            name=f'{split}_{"drop" if drop else "keep"}'
            key=f'2015:{name}'
            eid=str(group*100+int(drop))
            events.append(dict(event_key=key,event_id=eid,year='2015',tournament=name,
                               exclude='yes' if drop else 'no'))
            splits.append(dict(event_key=key,split=split))
            for i in range(6):
                iid=f'{name}_{i}'; pre=i%3==0
                current=np.nan if pre else float(i%3-1)
                target=(-1. if i%2 else 1.)+(current if not pre else 0)
                rows.append(dict(interview_id=iid,event_key=key,event_id=eid,player_id=str(i),
                    year='2015',stage='pre' if pre else 'post',current_round=0 if pre else 1,
                    current_relative=current,tournament_average=current,target=target,
                    target_strokes=72.,target_field_mean=70.,split=split,history_mean_8=i*.1,
                    history_mean_50=i*.05,history_std_50=2.,history_n_rounds=50,
                    history_missing=0,history_std_missing=0))
                interviews.append(dict(interview_id=iid,segments=[dict(answer=f'Answer {iid}',question='How?')]))
    data=pd.DataFrame(rows)
    data.to_parquet(source/'prediction_dataset.parquet',index=False)
    pd.DataFrame(interviews).to_parquet(source/'interviews.parquet',index=False)
    pd.DataFrame(splits).to_csv(source/'event_splits.csv',index=False)
    (source/'manifest.json').write_text('{}')
    policy=tmp_path/'exclusions.csv';pd.DataFrame(events).to_csv(policy,index=False)
    embeddings=tmp_path/'embeddings';embeddings.mkdir()
    vectors=np.arange(36*3,dtype=float).reshape(-1,3)/100
    np.savez(embeddings/'answers.npz',ids=data.interview_id.to_numpy(dtype=str),
             vectors=vectors,offsets=np.arange(37),mean_vectors=vectors)
    (embeddings/'answers.json').write_text(json.dumps({'input_hashes':{n:sha256(source/n)
        for n in ['prediction_dataset.parquet','interviews.parquet','event_splits.csv']}}))
    config=dict(data=str(source),embeddings=str(embeddings),task='regression',kind='linear',
        tournament_filter='screened',tournament_exclusions=str(policy),development_only=True,
        statistics_feature_set='current_history',models=['statistics','combined_bert_answers_scaled'],
        alphas=[.1,1.],Cs=[.1,1.])
    return source, policy, data, config


@pytest.mark.parametrize('task,positions',[
    ('regression',[0,1,2,3,4,5,12,13,14,15,16,17]),
    ('classification',[1,2,4,5,13,14,16,17])])
def test_screening_composes_with_stage_and_development_masks(tmp_path,task,positions):
    source,_,original,config=screening_fixture(tmp_path)
    before={name:sha256(source/name) for name in ['prediction_dataset.parquet','event_splits.csv']}
    config['task']=task
    full,data,text,keep,y=prepare_task_data(config)
    np.testing.assert_array_equal(np.flatnonzero(keep),positions)
    pd.testing.assert_frame_equal(full,original)
    pd.testing.assert_frame_equal(data,original.iloc[positions].reset_index(drop=True))
    assert text.interview_id.tolist()==data.interview_id.tolist()
    assert len(y)==len(positions)
    assert {name:sha256(source/name) for name in before}==before


def test_all_mode_and_legacy_default_preserve_original_cohort(tmp_path):
    from models.screening import event_screening
    _,_,original,config=screening_fixture(tmp_path)
    config['tournament_filter']='all'
    explicit=prepare_task_data(config)[1]
    del config['tournament_filter'];del config['tournament_exclusions']
    legacy=prepare_task_data(config)[1]
    pd.testing.assert_frame_equal(explicit,legacy)
    assert len(legacy)==24
    assert event_screening(config,original).selected.all()


@pytest.mark.parametrize('mode',['exclude',True,None])
def test_invalid_mode_is_not_silently_treated_as_all(tmp_path,mode):
    _,_,_,config=screening_fixture(tmp_path);config['tournament_filter']=mode
    with pytest.raises(ValueError,match='tournament_filter'):
        prepare_task_data(config)


def test_screened_mode_requires_a_policy(tmp_path):
    _,_,_,config=screening_fixture(tmp_path);del config['tournament_exclusions']
    with pytest.raises(ValueError,match='tournament_exclusions'):
        prepare_task_data(config)


@pytest.mark.parametrize('column,value',[
    ('exclude','unknown'),('exclude',''),('event_id',''),('year','20x5'),
    ('tournament','different'),('event_key','2016:train_keep')])
def test_invalid_policy_rows_fail_before_selection(tmp_path,column,value):
    from models.screening import load_exclusions
    _,policy,_,_=screening_fixture(tmp_path)
    rows=pd.read_csv(policy,dtype=str,keep_default_na=False);rows.loc[0,column]=value
    rows.to_csv(policy,index=False)
    with pytest.raises(ValueError):load_exclusions(policy)


@pytest.mark.parametrize('column,conflict',[('exclude','yes'),('event_id','9999')])
def test_duplicate_policy_columns_cannot_silently_choose_one_value(tmp_path,column,conflict):
    from models.screening import load_exclusions
    policy=tmp_path/'ambiguous.csv'
    policy.write_text(f'event_key,event_id,year,tournament,exclude,"{column}"\n'
                      f'2015:Test,123,2015,Test,no,{conflict}\n')
    with pytest.raises(ValueError,match='Duplicate.*column'):
        load_exclusions(policy)


@pytest.mark.parametrize('duplicate',['event_key','event_id'])
def test_duplicate_event_identities_are_rejected(tmp_path,duplicate):
    from models.screening import load_exclusions
    _,policy,_,_=screening_fixture(tmp_path)
    rows=pd.read_csv(policy,dtype=str)
    if duplicate=='event_key': rows=pd.concat([rows,rows.iloc[:1]],ignore_index=True)
    else: rows.loc[1,'event_id']=rows.loc[0,'event_id']
    rows.to_csv(policy,index=False)
    with pytest.raises(ValueError,match='Duplicate'):load_exclusions(policy)


@pytest.mark.parametrize('problem',['missing','id_mismatch','year_mismatch'])
def test_missing_or_mismatched_snapshot_events_cannot_pass_screening(tmp_path,problem):
    source,policy,data,config=screening_fixture(tmp_path)
    rows=pd.read_csv(policy,dtype=str)
    if problem=='missing':rows=rows.iloc[1:]
    elif problem=='id_mismatch':rows.loc[0,'event_id']='9999'
    else:
        data.loc[data.event_key.eq('2015:train_keep'),'year']='2016'
        data.to_parquet(source/'prediction_dataset.parquet',index=False)
    rows.to_csv(policy,index=False)
    with pytest.raises(ValueError,match='coverage|identity'):
        prepare_task_data(config)


def test_future_policy_rows_do_not_add_examples_and_audit_counts_are_explicit(tmp_path):
    from models.screening import event_screening, screening_summary
    _,policy,data,config=screening_fixture(tmp_path)
    rows=pd.read_csv(policy,dtype=str)
    rows.loc[len(rows)]=dict(event_key='2025:Future',event_id='9999',year='2025',tournament='Future',exclude='no')
    rows.to_csv(policy,index=False)
    audit=event_screening(config,data)
    assert len(audit)==6 and audit.selected.sum()==3
    assert audit.examples.sum()==36
    summary=screening_summary(audit)
    assert summary['events_before']==6 and summary['events_retained']==3
    assert summary['examples_before']==36 and summary['examples_retained']==18
    assert len(prepare_task_data(config)[1])==12


def test_policy_digest_identifies_exact_bytes_and_detects_changes(tmp_path):
    from models.screening import load_exclusions
    _,policy,_,config=screening_fixture(tmp_path)
    digest=sha256(policy)
    assert load_exclusions(policy).attrs['sha256']==digest
    config['tournament_exclusions_sha256']=digest
    with policy.open('a') as f:f.write('\n')
    with pytest.raises(ValueError,match='hash|changed'):
        prepare_task_data(config)


@pytest.mark.parametrize('split',['train','validation'])
def test_screening_requires_remaining_training_and_validation_rows(tmp_path,split):
    _,policy,_,config=screening_fixture(tmp_path)
    rows=pd.read_csv(policy,dtype=str);rows.loc[rows.tournament.str.startswith(split),'exclude']='yes'
    rows.to_csv(policy,index=False)
    with pytest.raises(ValueError,match='nonempty'):
        prepare_task_data(config)


def execute_cli(tmp_path,config,monkeypatch,mode='screened',name='run',policy=None):
    from models.train import main
    output=tmp_path/name
    configured=dict(config,output=str(output))
    path=tmp_path/(name+'.json');path.write_text(json.dumps(configured))
    argv=['train','--config',str(path),'--tournament-filter',mode]
    if policy is not None:argv+=['--tournament-exclusions',str(policy)]
    monkeypatch.setattr(sys,'argv',argv)
    main()
    return output


@pytest.mark.parametrize('task',['regression','classification'])
@pytest.mark.parametrize('mode',['all','screened'])
def test_cli_override_records_policy_and_aligns_real_model_inputs(tmp_path,monkeypatch,task,mode):
    _,policy,data,config=screening_fixture(tmp_path)
    config.update(task=task,tournament_filter='all' if mode=='screened' else 'screened',
                  tournament_exclusions='missing-config-policy.csv')
    out=execute_cli(tmp_path,config,monkeypatch,mode=mode,policy=policy)
    pred=pd.read_csv(out/'predictions.csv')
    positions=([0,1,2,3,4,5,12,13,14,15,16,17] if mode=='screened' else list(range(24)))
    if task=='classification':positions=[i for i in positions if i%6 not in (0,3)]
    expected=data.iloc[positions]
    assert pred.interview_id.tolist()==expected.interview_id.tolist()
    assert not pred.split.eq('test').any()
    saved=json.loads((out/'config.json').read_text())
    meta=json.loads((out/'metadata.json').read_text())
    assert saved['tournament_filter']==mode
    assert saved['tournament_exclusions_sha256']==sha256(policy)
    assert (out/'tournament_exclusions.csv').read_bytes()==policy.read_bytes()
    audit=pd.read_csv(out/'tournament_screening.csv')
    assert audit.selected.sum()==(3 if mode=='screened' else 6)
    assert saved['tournament_screening']['examples_retained']==(18 if mode=='screened' else 36)
    assert f'Tournament filter: {mode}' in (out/'REPORT.md').read_text()
    assert all(set(value)=={'train','validation'} for value in meta['metrics'].values())
    if task=='classification':assert set(meta['class_balance'])=={'train','validation'}
    # Independent literal positions catch a wrong embedding slice after filtering.
    with (out/'models.pkl').open('rb') as f:fitted=pickle.load(f)
    transforms=fitted['transforms'];model='combined_bert_answers_scaled'
    vectors=np.arange(36*3,dtype=float).reshape(-1,3)/100
    matrix=np.column_stack([transforms['statistics'].transform(expected),
        transforms['bert_answers_scaled'].transform(vectors[positions])])
    if task=='regression':
        np.testing.assert_allclose(pred[model+'__prediction'],fitted['models'][model].predict(matrix))
    else:
        np.testing.assert_allclose(pred[model+'__probability'],fitted['models'][model].predict_proba(matrix)[:,1])


@pytest.mark.parametrize('task',['regression','classification'])
def test_excluded_scores_cannot_change_fit_or_validation_selection(tmp_path,monkeypatch,task):
    source,_,data,config=screening_fixture(tmp_path)
    config.update(task=task,models=['statistics'])
    first=execute_cli(tmp_path,config,monkeypatch,name='before')
    excluded=data.event_key.str.contains('_drop') | data.split.eq('test')
    for column in ['target','current_relative','tournament_average','history_mean_8','history_mean_50']:
        data.loc[excluded,column]=99999.
    data.to_parquet(source/'prediction_dataset.parquet',index=False)
    second=execute_cli(tmp_path,config,monkeypatch,name='after')
    pd.testing.assert_frame_equal(pd.read_csv(first/'predictions.csv'),pd.read_csv(second/'predictions.csv'))
    a=json.loads((first/'metadata.json').read_text());b=json.loads((second/'metadata.json').read_text())
    assert a['tuning']==b['tuning'] and a['thresholds']==b['thresholds']


@pytest.mark.parametrize('changed',['source','tournament_exclusions.csv','tournament_screening.csv'])
def test_policy_or_audit_mutation_during_fit_prevents_result_publication(tmp_path,monkeypatch,changed):
    from models import train
    _,policy,_,config=screening_fixture(tmp_path);config['models']=['statistics']
    fit=train.fit_model
    def mutate_after_fit(*args,**kwargs):
        result=fit(*args,**kwargs)
        path=policy if changed=='source' else tmp_path/'run'/changed
        with path.open('a') as f:f.write('\n')
        return result
    monkeypatch.setattr(train,'fit_model',mutate_after_fit)
    with pytest.raises(ValueError,match='hash|changed'):
        execute_cli(tmp_path,config,monkeypatch)
    assert not (tmp_path/'run/predictions.csv').exists()
    assert not (tmp_path/'run/metadata.json').exists()


def test_neural_shared_preparation_preserves_selected_segment_positions(tmp_path):
    _,_,_,config=screening_fixture(tmp_path)
    config.update(kind='attention',statistics_feature_set='current',development_only=False)
    full,data,_,keep,_=prepare_task_data(config)
    assert len(full)==36 and len(data)==18
    np.testing.assert_array_equal(np.flatnonzero(keep),[0,1,2,3,4,5,12,13,14,15,16,17,24,25,26,27,28,29])
