"""Hand-computed comparisons guard the scientific unit of analysis."""
import numpy as np
import pandas as pd
import pytest


def predictions():
    rows = []
    for iid, event in [('a1', 'a'), ('a2', 'a'), ('b1', 'b')]:
        for seed in [42, 43]:
            for condition, draw, value, removed in [('full', -1, 1., None), ('top', -1, 0., 0),
                    ('bottom', -1, 1.25, 1), ('random', 0, 1.5, 1), ('random', 1, 1.5, 1),
                    ('random_length', 0, 1.5, 1), ('random_length', 1, 1.5, 1)]:
                rows.append(dict(interview_id=iid, event_key=event, stage='post', split='validation',
                    seed=seed, model='attention', condition=condition, draw=draw,
                    removed_index=removed, removed_word_count=0 if removed is None else 10,
                    eligible=True, length_informative=True, label=2., prediction=value))
    return pd.DataFrame(rows)


def test_effect_signs_are_hand_computable():
    from models.ablation_report import effect_rows, summarize
    effects = effect_rows(predictions())
    assert effects.loc[effects.condition.eq('top'), 'absolute_change'].eq(1.).all()
    assert effects.loc[effects.condition.eq('top'), 'error_change'].eq(1.).all()
    assert effects.loc[effects.condition.eq('random'), 'error_change'].eq(-.5).all()
    summary = summarize(effects)
    contrast = summary['models']['attention']['contrasts']['top_minus_random']
    assert contrast['error_change']['estimate'] == 1.5
    assert contrast['absolute_change']['estimate'] == .5


def test_random_metrics_precede_averaging():
    from models.ablation_report import effect_rows, summarize
    frame = predictions()
    frame.loc[frame.condition.eq('random') & frame.draw.eq(0), 'prediction'] = 1.
    frame.loc[frame.condition.eq('random') & frame.draw.eq(1), 'prediction'] = 3.
    summary = summarize(effect_rows(frame))
    metrics = summary['models']['attention']['conditions']['random']['mean']
    assert metrics['MAE'] == 1.  # Averaging predictions first would give zero.
    assert metrics['RMSE'] == 1.


def test_bootstrap_preserves_event_pairs():
    from models.ablation_report import effect_rows, summarize
    effects = effect_rows(predictions())
    summary = summarize(effects)
    contrast = summary['models']['attention']['contrasts']['top_minus_random']['error_change']
    assert contrast['interval_95'] == [1.5, 1.5]
    assert contrast['interviews'] == 3 and contrast['events'] == 2 and contrast['draws'] == 2000
    repeated = summarize(pd.concat([effects, effects], ignore_index=True))
    assert summary == repeated


def test_unequal_event_sizes_weight_interviews_and_single_event_has_no_interval():
    from models.ablation_report import effect_rows, summarize
    frame = predictions()
    frame.loc[frame.interview_id.eq('b1') & frame.condition.eq('top'), 'prediction'] = -3.
    result = summarize(effect_rows(frame))['models']['attention']['contrasts']['top_minus_random']['error_change']
    assert result['estimate'] == 2.5  # (1.5 + 1.5 + 4.5) / 3, not event mean 3.
    single = summarize(effect_rows(frame[frame.event_key.eq('a')]))
    assert single['models']['attention']['contrasts']['top_minus_random']['error_change']['interval_95'] is None


def test_length_sensitivity_uses_same_informative_cohort_across_seeds():
    from models.ablation_report import effect_rows, summarize
    frame = predictions()
    frame.loc[frame.interview_id.eq('a1') & frame.seed.eq(43), 'length_informative'] = False
    result = summarize(effect_rows(frame))['models']['attention']['length_sensitivity']
    assert result['interviews'] == 2
    assert result['conditions']['full']['interviews'] == 2
    assert result['conditions']['top']['interviews'] == 2


def test_effect_rows_reject_mismatched_labels_duplicate_baselines_and_test_rows():
    from models.ablation_report import effect_rows
    frame = predictions()
    for bad in [pd.concat([frame, frame[frame.condition.eq('full')]]),
                frame.assign(split='test')]:
        with pytest.raises(ValueError):
            effect_rows(bad)
    frame.loc[frame.condition.eq('top'), 'label'] = 20.
    with pytest.raises(ValueError, match='label|identity'):
        effect_rows(frame)


def test_case_selection_signs_ties_and_shortages():
    from models.ablation_report import effect_rows, select_cases
    effects = effect_rows(predictions())
    cases = select_cases(effects, per_bucket=1)
    assert cases.interview_id.tolist() == ['a1', 'a2', 'b1']
    assert cases.bucket.tolist() == ['largest_error', 'helpful_top', 'random']
    assert cases.attrs['shortages'] == {'largest_error': 0, 'helpful_top': 0, 'harmful_top': 1, 'random': 0}
    pd.testing.assert_frame_equal(cases, select_cases(effects.sample(frac=1, random_state=2), per_bucket=1))
    assert cases.interview_id.is_unique


def test_report_exposes_coverage_categories_and_limits(tmp_path):
    from models.ablation_report import effect_rows, summarize, select_cases, write_report
    frame = predictions()
    frame.loc[frame.interview_id.eq('b1'), 'eligible'] = False
    frame.loc[frame.interview_id.eq('b1'), 'prediction'] = 1.
    effects = effect_rows(frame)
    summary = summarize(effects)
    assert summary['coverage']['singleton_interviews'] == 1
    segments = pd.DataFrame([dict(interview_id=iid, event_key='a', stage='post', seed=s,
        segment_index=0, question='Tomorrow?', answer='I am ready.', word_count=3,
        categories='["confidence"]', weight=1.) for iid in ['a1', 'a2', 'b1'] for s in [42, 43]])
    cases = select_cases(effects, per_bucket=1)
    write_report(tmp_path, segments, effects, summary, cases, pd.DataFrame())
    report = (tmp_path / 'REPORT.md').read_text()
    assert 'singleton' in report and 'validation' in report.lower()
    assert 'pooling weights' in report and 'input distribution' in report
    assert 'confidence' in report and 'segment frequency' in report
    assert 'Awaiting human review' in (tmp_path / 'cases.md').read_text()
