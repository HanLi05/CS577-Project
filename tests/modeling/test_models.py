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
