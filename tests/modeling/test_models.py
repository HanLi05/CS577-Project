import numpy as np
import pandas as pd
import pytest
pytest.importorskip('sklearn')
from models.evaluate import classification_metrics
from models.features import statistics_transformer
from models.blend import choose_blend
from models.linear import fit_model


def test_minority_failure_is_not_hidden_by_accuracy():
    m=classification_metrics([0,0,0,1],np.full(4,.25))
    assert m['accuracy']==.75 and m['balanced_accuracy']==.5
    assert m['improved_recall']==0 and m['ROC_AUC']==.5
    assert m['confusion_matrix']==[[3,0],[1,0]]


def test_preprocessing_fits_training_only():
    data=pd.DataFrame(dict(current_relative=[1.,3.,1000.],tournament_average=[2.,4.,999.],current_round=[1,2,3]))
    transform=statistics_transformer().fit(data.iloc[:2])
    scaler=transform.named_transformers_['scores'].named_steps['standardscaler']
    assert np.allclose(scaler.mean_,[2.,3.])


def test_blending_does_not_force_uninformative_text():
    weight,threshold,_=choose_blend(np.array([0,0,1,1]),np.array([.1,.2,.8,.9]),np.full(4,.5),'classification')
    assert weight==0 and threshold is not None


def test_negative_control_shuffles_paired_language_only_within_training_rows():
    from models.train import shuffle_training_language
    text = pd.DataFrame({'segments': [[{'answer': f'row {i}'}] for i in range(10)]})
    vectors = {'answers': np.arange(10).reshape(-1, 1), 'qa': np.arange(10).reshape(-1, 1) + 100}
    train = np.array([True] * 6 + [False] * 4)
    changed, embeddings = shuffle_training_language(text, vectors, train, seed=42)
    ids = np.array([int(s[0]['answer'].split()[-1]) for s in changed.segments])
    assert sorted(ids[:6]) == list(range(6)) and ids[:6].tolist() != list(range(6))
    assert ids[6:].tolist() == [6, 7, 8, 9]
    np.testing.assert_array_equal(embeddings['answers'][:, 0], ids)
    np.testing.assert_array_equal(embeddings['qa'][:, 0], ids + 100)
    assert text.iloc[0].segments == [{'answer': 'row 0'}]
    np.testing.assert_array_equal(vectors['answers'][:, 0], np.arange(10))
    again, _ = shuffle_training_language(text, vectors, train, seed=42)
    pd.testing.assert_frame_equal(changed, again)


def test_ridge_hyperparameter_selection_does_not_use_test_labels():
    x=np.arange(12,dtype=float).reshape(-1,1);y=2*x.ravel()+1
    train=np.arange(12)<6;val=(np.arange(12)>=6)&(np.arange(12)<9)
    a,_,_=fit_model('regression',x,y,train,val,{'alphas':[.01,100.]})
    changed=y.copy();changed[9:]=10000
    b,_,_=fit_model('regression',x,changed,train,val,{'alphas':[.01,100.]})
    assert a.alpha==b.alpha and np.allclose(a.coef_,b.coef_)

def test_paired_bootstrap_is_zero_for_identical_predictions():
    from models.evaluate import event_bootstrap
    frame=pd.DataFrame(dict(event_key=['a','a','b','b'],split=['test']*4,
                            label=[0,1,0,1],a__prediction=[0,1,0,1],b__prediction=[0,1,0,1],
                            a__probability=[.1,.9,.1,.9],b__probability=[.1,.9,.1,.9]))
    result=event_bootstrap(frame,'classification','a','b','macro_F1',draws=20)
    assert result['interval_95']==[0.,0.]


def history_frame():
    return pd.DataFrame(dict(current_relative=[-2., 2., 0., 999.],
        tournament_average=[-2., 2., 0., 999.], current_round=[1, 2, 3, 0],
        history_mean_8=[-1., 1., np.nan, 1000.], history_mean_50=[-2., 2., np.nan, 2000.],
        history_std_50=[2., 4., np.nan, 3000.], history_n_rounds=[8, 50, 0, 100],
        history_missing=[0, 0, 1, 0], history_std_missing=[0, 0, 1, 0],
        target=[10000., 20000., 30000., 40000.]))


def test_current_history_preserves_reference_and_excludes_outcome_columns():
    data = history_frame()
    original = statistics_transformer().fit(data.iloc[:3])
    explicit = statistics_transformer('current').fit(data.iloc[:3])
    np.testing.assert_array_equal(original.transform(data), explicit.transform(data))
    extended = statistics_transformer('current_history').fit(data.iloc[:3])
    changed = data.copy(); changed['target'] = -90000.
    np.testing.assert_array_equal(extended.transform(data), extended.transform(changed))
    assert extended.transform(data).shape[1] == original.transform(data).shape[1] + 6
    assert np.isfinite(extended.transform(data)).all()


def test_history_imputation_and_scaling_use_only_training_rows():
    data = history_frame()
    transform = statistics_transformer('history').fit(data.iloc[:3])
    result = transform.transform(data)
    changed = data.copy(); changed.loc[3, 'history_mean_8'] = -99999.
    other = statistics_transformer('history').fit(changed.iloc[:3])
    np.testing.assert_array_equal(result[:3], other.transform(changed)[:3])
    # Training observations [-1, 1, missing] impute missing to zero, then center at zero.
    assert result[2, 0] == 0. and result[0, 0] == pytest.approx(-np.sqrt(1.5))


def test_history_absent_in_training_keeps_stable_columns_and_flags():
    data = history_frame()
    data.loc[:2, ['history_mean_8', 'history_mean_50', 'history_std_50']] = np.nan
    data.loc[:2, 'history_n_rounds'] = 0
    data.loc[:2, ['history_missing', 'history_std_missing']] = 1
    transform = statistics_transformer('history').fit(data.iloc[:3])
    result = transform.transform(data)
    assert result.shape == (4, 6) and np.isfinite(result).all()
    np.testing.assert_array_equal(result[:3, :4], np.zeros((3, 4)))
    np.testing.assert_array_equal(result[:3, -2:], np.ones((3, 2)))
    np.testing.assert_array_equal(result[3, -2:], [0., 0.])


def test_combined_text_uses_selected_history_features():
    from models.features import build_features
    data = history_frame()
    text = pd.DataFrame({'segments': [[{'answer': 'hello'}]] * 4})
    result, _ = build_features(data, text, np.array([True, True, True, False]),
        ['statistics', 'combined_bert_answers'], {'answers': np.ones((4, 3))},
        statistics_feature_set='current_history')
    np.testing.assert_array_equal(result['combined_bert_answers'][:, :-3], result['statistics'])
    assert result['statistics'].shape[1] == 12


@pytest.mark.parametrize('feature_set', ['current', 'history', 'current_history'])
@pytest.mark.parametrize('task', ['regression', 'classification'])
def test_linear_models_fit_all_numeric_feature_sets(feature_set, task):
    data = pd.concat([history_frame().iloc[:3]] * 4, ignore_index=True)
    train = np.arange(12) < 6
    validation = (np.arange(12) >= 6) & (np.arange(12) < 10)
    values = statistics_transformer(feature_set).fit(data.loc[train]).transform(data)
    y = np.array([0., 1.] * 6)
    fitted, _, _ = fit_model(task, values, y, train, validation, {'alphas': [1.], 'Cs': [1.]})
    assert np.isfinite(fitted.predict(values)).all()


def test_unknown_statistics_feature_set_is_rejected():
    with pytest.raises(ValueError, match='feature set'):
        statistics_transformer('misspelled')
