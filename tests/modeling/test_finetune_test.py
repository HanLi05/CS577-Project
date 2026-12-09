import numpy as np
import pandas as pd
import pytest

from models.finetune_test import CONDITIONS, SEEDS, load_check, markdown, summarize


def synthetic(task, n_events=6, per_event=10, seed=0):
    rng = np.random.default_rng(seed)
    n = n_events * per_event
    frame = pd.DataFrame(dict(interview_id=[f'i{k}' for k in range(n)],
                              event_key=np.repeat([f'e{k}' for k in range(n_events)], per_event),
                              split='test', year=np.repeat([2016, 2018, 2020, 2021, 2023, 2024], per_event)))
    if task == 'regression':
        frame['label'] = rng.normal(size=n)
        for name in [f'{c}_{s}' for c in CONDITIONS for s in SEEDS] + ['statistics']:
            frame[name + '__prediction'] = frame.label + rng.normal(scale=.5, size=n)
    else:
        frame['label'] = np.tile([0, 1], n // 2)
        for name in [f'{c}_{s}' for c in CONDITIONS for s in SEEDS] + ['statistics']:
            probability = np.clip(frame.label * .6 + rng.uniform(0, .4, n), 0, 1)
            frame[name + '__probability'] = probability
            frame[name + '__prediction'] = (probability >= .5).astype(int)
    return frame


@pytest.mark.parametrize('task,metric', [('regression', 'MAE'), ('classification', 'macro_F1')])
def test_summary_reports_both_populations_and_paired_intervals(task, metric):
    result = summarize(task, synthetic(task), draws=200)
    assert set(result) == {'all_test', 'unseen_2021_plus'}
    assert result['all_test']['rows'] == 60 and result['all_test']['events'] == 6
    assert result['unseen_2021_plus']['rows'] == 30 and result['unseen_2021_plus']['events'] == 3
    models = result['all_test']['models']
    assert set(models) == {'frozen', 'finetune_top2', 'statistics'}
    assert models['statistics'][metric]['sd'] == 0
    for pair in result['all_test']['paired']:
        low, high = pair['interval_95']
        assert pair['metric'] == metric and low <= high
    first = result['all_test']['paired'][0]
    assert first['comparison'] == 'finetune_top2 - frozen'
    assert first['difference'] == pytest.approx(models['finetune_top2'][metric]['mean'] - models['frozen'][metric]['mean'])
    assert summarize(task, synthetic(task), draws=200) == result  # seeded bootstrap is deterministic


def test_markdown_lists_every_population():
    summary = dict(generated_at='now', tasks={t: dict(results=summarize(t, synthetic(t), draws=50))
                                             for t in ('regression', 'classification')})
    text = markdown(summary)
    for heading in ['regression: all_test', 'regression: unseen_2021_plus', 'classification: all_test']:
        assert heading in text
    assert 'finetune_top2 - frozen' in text


def test_load_check_compares_validation_predictions():
    frame = synthetic('classification')
    frame['split'] = 'validation'
    saved = frame.copy()
    check = load_check(frame, saved, regression=False)
    assert all(c['max_abs_diff'] == 0 and c['label_agreement'] == 1 for c in check.values())
    saved['frozen_42__probability'] += .25
    saved['frozen_42__prediction'] = 1 - saved['frozen_42__prediction']
    changed = load_check(frame, saved, regression=False)['frozen_42']
    assert changed['max_abs_diff'] == pytest.approx(.25) and changed['label_agreement'] == 0
