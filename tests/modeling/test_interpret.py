"""Interpretability commands read development runs only and never expose test rows."""
import json
import sys

import numpy as np
import pandas as pd
import pytest

from tests.modeling.test_forward import multi_segment_fixture


def run(tmp_path, monkeypatch, name, config):
    from models.train import main
    path = tmp_path / f'{name}.json'
    path.write_text(json.dumps(dict(config, output=str(tmp_path / name))))
    monkeypatch.setattr(sys, 'argv', ['train', '--config', str(path)])
    main()
    return tmp_path / name


def test_attention_weights_are_tagged_and_sum_to_one(tmp_path, monkeypatch):
    pytest.importorskip('torch')
    from models.interpret import attention_weights
    source, embeddings = multi_segment_fixture(tmp_path)
    directory = run(tmp_path, monkeypatch, 'attention', dict(
        data=str(source), embeddings=str(embeddings), kind='attention', task='regression',
        representation='answers', pooling=['mean_pool', 'attention'], seeds=[42, 43], development_only=True,
        statistics_feature_set='current_history', device='cpu',
        architecture={'width': 8, 'layers': 1, 'heads': 2, 'dropout': 0.1},
        training={'batch_size': 8, 'max_epochs': 1, 'patience': 1, 'threads': 1}))
    frame, summary, lexicon = attention_weights(directory)
    assert set(frame.model) == {'attention_42', 'attention_43'}  # mean pooling has no learned weights
    assert frame.interview_id.str.startswith('validation_').all()
    sums = frame.groupby(['model', 'interview_id']).weight.sum()
    np.testing.assert_allclose(sums, 1., rtol=1e-5)
    assert set(frame.segments) == {1, 2, 3}
    tomorrow = frame.answer.str.contains('Tomorrow')
    assert frame.loc[tomorrow, 'upcoming_rounds'].all() and frame.loc[tomorrow, 'forward'].all()
    assert set(summary.group) >= {'all', 'forward', 'nonforward', 'upcoming_rounds'}
    np.testing.assert_allclose(summary.set_index('group').loc['all', 'mean_relative_weight'], 1., rtol=1e-5)
    assert lexicon['lexicon'] == 'forward_lexicon_v1'


def test_residuals_and_coefficients_from_a_linear_run(tmp_path, monkeypatch):
    from models.interpret import residuals, coefficients
    source, embeddings = multi_segment_fixture(tmp_path)
    directory = run(tmp_path, monkeypatch, 'linear', dict(
        data=str(source), embeddings=str(embeddings), kind='linear', task='regression', development_only=True,
        statistics_feature_set='current_history', models=['statistics', 'tfidf_qa', 'combined_tfidf_qa'],
        alphas=[1.]))
    breakdowns, worst = residuals(directory, 'statistics', top=5)
    assert breakdowns['stage'].n.sum() == 12 and set(breakdowns['stage'].stage) == {'pre', 'post'}
    assert 'pre' in set(breakdowns['current_band'].current_band.astype(str))
    assert len(worst) == 5 and worst.interview_id.str.startswith('validation_').all()
    assert worst.residual.abs().is_monotonic_decreasing
    with pytest.raises(ValueError, match='Unknown model'):
        residuals(directory, 'missing')
    for model in ['tfidf_qa', 'combined_tfidf_qa']:
        positive, negative, direction = coefficients(directory, model, top=3)
        assert len(positive) == 3 and positive.coefficient.is_monotonic_decreasing
        assert negative.coefficient.is_monotonic_increasing and 'next round' in direction
    with pytest.raises(ValueError):
        coefficients(directory, 'statistics')


def test_non_development_runs_are_refused(tmp_path):
    from models.interpret import load_run
    (tmp_path / 'config.json').write_text(json.dumps(dict(development_only=False)))
    with pytest.raises(ValueError, match='development-only'):
        load_run(tmp_path)
