import numpy as np
import pandas as pd
import pytest
pytest.importorskip('sklearn')
from models.dataset import build_examples, assign_splits
from models.linear import improvement_labels


def fixture():
    scores = pd.DataFrame([dict(event_key='e',event_id='1',player_id=p,round=str(r),complete=True,strokes=v)
                           for p,r,v in [('p',1,68),('q',1,72),('p',2,75),('q',2,71)]])
    interviews = pd.DataFrame([dict(interview_id=i,event_key='e',event_id='1',player_id='p',year='2015',interview_stage='post_round_1',round='1') for i in ['b','a']])
    return interviews,scores


def test_full_field_target_dedup_and_future_feature_isolation():
    interviews,scores=fixture();data,audit=build_examples(interviews,scores)
    assert len(data)==1 and data.iloc[0].interview_id=='a'
    assert data.iloc[0].current_relative==-2 and data.iloc[0].target==2
    assert audit.iloc[0].reason=='duplicate_player_event_round'
    changed=scores.copy();changed.loc[(changed.player_id=='p')&(changed['round']=='2'),'strokes']+=10
    other,_=build_examples(interviews,changed)
    assert other.iloc[0].current_relative==data.iloc[0].current_relative
    assert other.iloc[0].tournament_average==data.iloc[0].tournament_average
    assert other.iloc[0].target!=data.iloc[0].target


def test_pre_tournament_missing_features_and_required_target():
    interviews,scores=fixture();interviews=interviews.iloc[:1].copy()
    interviews['interview_stage']='pre_round_1';interviews['round']=''
    data,_=build_examples(interviews,scores)
    assert data.iloc[0].target==-2 and np.isnan(data.iloc[0].current_relative)
    assert np.isnan(data.iloc[0].tournament_average)
    data,audit=build_examples(interviews,scores[scores['round']!='1'])
    assert data.empty and audit.iloc[0].reason=='missing_target'


def test_conflicting_scores_are_rejected():
    interviews,scores=fixture()
    with pytest.raises(ValueError,match='Duplicate'):
        build_examples(interviews,pd.concat([scores,scores.iloc[:1]]))


def test_event_split_is_fixed_grouped_and_random():
    data=pd.DataFrame({'event_key':[f'event_{i}' for i in range(20) for _ in range(3)]})
    a,splits=assign_splits(data);b,again=assign_splits(data)
    assert a.equals(b) and splits.equals(again)
    assert a.groupby('event_key').split.nunique().max()==1
    assert splits.split.value_counts().to_dict()=={'train':16,'test':2,'validation':2}


def test_expanding_years_preserves_old_splits_and_randomizes_only_added_events():
    old = pd.DataFrame({'event_key': [f'2015:event_{i}' for i in range(20)]})
    _, previous = assign_splits(old)
    added = pd.DataFrame({'event_key': [f'2025:event_{i}' for i in range(10)]})
    data = pd.concat([old, added, added], ignore_index=True)
    expanded, mapping = assign_splits(data, existing_splits=previous)
    actual = mapping.set_index('event_key').split
    assert actual.loc[previous.event_key].tolist() == previous.split.tolist()
    assert actual.loc[added.event_key].value_counts().to_dict() == {'train': 8, 'test': 1, 'validation': 1}
    assert expanded.groupby('event_key').split.nunique().eq(1).all()
    _, shuffled = assign_splits(data.sample(frac=1, random_state=4), existing_splits=previous)
    pd.testing.assert_frame_equal(mapping, shuffled)


def test_expansion_with_one_new_event_keeps_existing_holdouts():
    old = pd.DataFrame({'event_key': ['a', 'b', 'c'], 'split': ['train', 'validation', 'test']})
    _, mapping = assign_splits(pd.DataFrame({'event_key': ['a', 'b', 'c', 'd']}), existing_splits=old)
    assert mapping.set_index('event_key').split.to_dict() == {'a': 'train', 'b': 'validation', 'c': 'test', 'd': 'train'}


@pytest.mark.parametrize('problem', ['duplicate', 'unknown_split', 'missing_event', 'blank_event'])
def test_expansion_rejects_invalid_or_lost_preserved_event_assignments(problem):
    old = pd.DataFrame({'event_key': ['a', 'b', 'c'], 'split': ['train', 'validation', 'test']})
    if problem == 'duplicate': old = pd.concat([old, old.iloc[:1]])
    if problem == 'unknown_split': old.loc[0, 'split'] = 'testing'
    if problem == 'missing_event': old.loc[0, 'event_key'] = 'lost'
    if problem == 'blank_event': old.loc[0, 'event_key'] = ''
    with pytest.raises(ValueError, match='[Pp]reserved'):
        assign_splits(pd.DataFrame({'event_key': ['a', 'b', 'c', 'd']}), existing_splits=old)


def test_improvement_direction_and_ties():
    assert improvement_labels([-4,-4,2,1],[0,-5,1,1]).tolist()==[0,1,1,0]
    assert improvement_labels([1],[1-1e-12]).tolist()==[0]
