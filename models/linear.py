"""Validation-selected Ridge/logistic models and constant baselines."""
import warnings
import numpy as np
from scipy import sparse
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import mean_absolute_error, f1_score, roc_auc_score
from sklearn.exceptions import ConvergenceWarning

DEFAULT_ALPHAS = [.01, .1, 1., 10., 100., 1000., 10000., 100000.]
DEFAULT_CS = [.01, .1, 1., 10., 100.]
THRESHOLDS = np.arange(.05, 1., .05)


def improvement_labels(current, future):
    """Lower is better. Differences within 1e-9 are treated as ties/not improved."""
    return (np.asarray(future) < np.asarray(current) - 1e-9).astype(int)


def choose_threshold(y, probability):
    choices = [(float(f1_score(y, probability >= t, labels=[0, 1], average='macro', zero_division=0)),
                -abs(float(t) - .5), float(t)) for t in THRESHOLDS]
    score, _, threshold = max(choices)
    return score, threshold


def fit_model(task, features, y, train, validation, config):
    best, trials = None, []
    if task == 'regression':
        for alpha in config.get('alphas', DEFAULT_ALPHAS):
            solver = config.get('ridge_solver', 'auto')
            if sparse.issparse(features) and solver == 'auto':
                solver = 'lsqr'
            model = Ridge(alpha=alpha, solver=solver, tol=1e-6, max_iter=10000)
            model.fit(features[train], y[train])
            score = float(mean_absolute_error(y[validation], model.predict(features[validation])))
            trials.append(dict(alpha=alpha, validation_MAE=score))
            if best is None or score < best[0]:
                best = (score, model)
        return best[1], None, trials
    features = sparse.csr_matrix(features)
    for c in config.get('Cs', DEFAULT_CS):
        model = LogisticRegression(C=c, solver='liblinear', max_iter=3000, tol=1e-6, random_state=42)
        with warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            model.fit(features[train], y[train])
        probability = model.predict_proba(features[validation])[:, 1]
        auc = float(roc_auc_score(y[validation], probability))
        for threshold in THRESHOLDS:
            f1 = float(f1_score(y[validation], probability >= threshold, labels=[0, 1],
                                average='macro', zero_division=0))
            rank = (f1, auc, -c, -abs(float(threshold) - .5))
            trials.append(dict(C=c, threshold=float(threshold), validation_macro_F1=f1,
                               validation_ROC_AUC=auc))
            if best is None or rank > best[0]:
                best = (rank, model, float(threshold))
    return best[1], best[2], trials
