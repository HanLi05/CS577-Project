"""Provider final metadata must support eligibility, rather than scheduled dates alone."""
import copy

import pytest


def metadata():
    return dict(id='123', name='Example Open', date='2014-01-02T05:00Z', endDate='2014-01-05T05:00Z',
        status={'type': {'completed': True, 'state': 'post', 'name': 'STATUS_FINAL'}},
        courses=[dict(id='c', holes=[{'number': i} for i in range(1, 19)])],
        competitions=[dict(id='123', endDate='2014-01-05T05:00Z',
            scoringSystem={'name': 'Medal'}, competitors=[{'type': 'athlete'}] * 2)])


def candidate():
    return dict(event_id='123', tournament='Example Open', start_date='2014-01-02',
                scheduled_end_date='2014-01-05')


def test_final_single_course_individual_medal_event_is_eligible():
    from models.history_policy import assess_event
    result = assess_event(candidate(), metadata(), 'https://example.org/final', 'a'*64)
    assert result['decision'] == 'include'
    assert result['completion_date'] == '2014-01-05'
    assert result['review_method'] == 'espn_final_metadata_v1'
    assert 'https://example.org/final' in result['evidence']


@pytest.mark.parametrize('issue', ['unfinished', 'team', 'stableford', 'multi_course',
                                  'missing_course', 'date_conflict', 'wrong_id', 'missing_status'])
def test_unsubstantiated_metadata_cannot_approve_history(issue):
    from models.history_policy import assess_event
    data = copy.deepcopy(metadata())
    if issue == 'unfinished': data['status']['type']['completed'] = False
    if issue == 'missing_status': data.pop('status')
    if issue == 'team': data['competitions'][0]['competitors'][0]['type'] = 'team'
    if issue == 'stableford': data['competitions'][0]['scoringSystem']['name'] = 'Stableford'
    if issue == 'multi_course': data['courses'].append(dict(id='other'))
    if issue == 'missing_course': data['courses'] = []
    if issue == 'date_conflict': data['endDate'] = '2014-01-06T05:00Z'
    if issue == 'wrong_id': data['id'] = 'other'
    result = assess_event(candidate(), data, 'https://example.org/final', 'a'*64)
    assert result['decision'] != 'include' and result['reason']


def test_known_format_exceptions_are_not_overridden_by_generic_provider_metadata():
    from models.history_policy import assess_event
    row = candidate(); row['tournament'] = 'TOUR Championship'
    data = metadata(); data['name'] = row['tournament']
    assert assess_event(row, data, 'https://example.org/final', 'a'*64)['decision'] == 'exclude'


def test_preserved_policy_keeps_date_overrides_and_evidence_exactly():
    import pandas as pd
    from models.history_policy import assess_event, preserved_policy_rows
    original = assess_event(candidate(), metadata(), 'https://example.org/final', 'a'*64)
    original.update(start_date='2014-01-03', review_method='documented_override', evidence='official correction')
    inventory = pd.DataFrame([candidate(), dict(candidate(), event_id='456', tournament='New Open')])
    kept = preserved_policy_rows(inventory, pd.DataFrame([original]))
    assert kept == {'123': original}


@pytest.mark.parametrize('problem', ['missing', 'renamed', 'duplicate'])
def test_preserved_policy_rejects_changed_event_identity(problem):
    import pandas as pd
    from models.history_policy import assess_event, preserved_policy_rows
    original = assess_event(candidate(), metadata(), 'https://example.org/final', 'a'*64)
    inventory = pd.DataFrame([candidate()])
    if problem == 'missing': inventory.loc[0, 'event_id'] = '456'
    if problem == 'renamed': inventory.loc[0, 'tournament'] = 'Different Open'
    if problem == 'duplicate': inventory = pd.concat([inventory, inventory])
    with pytest.raises(ValueError, match='[Pp]reserved|[Ii]nventory'):
        preserved_policy_rows(inventory, pd.DataFrame([original]))
