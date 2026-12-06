"""Validation grid helpers, language-only neural models and configurable head width."""
import json
import sys

import pandas as pd
import pytest

from models.tune import expand_grid, apply_overrides, select_best
from tests.modeling.test_history_runs import run_fixture


def test_grid_expansion_is_complete_and_stable():
    trials = expand_grid({'training.learning_rate': [1e-4, 1e-3], 'architecture.dropout': [.1, .3, .5]})
    assert len(trials) == 6
    assert trials[0] == {'architecture.dropout': .1, 'training.learning_rate': 1e-4}
    assert len({tuple(sorted(t.items())) for t in trials}) == 6
    for bad in [{}, {'a': []}, {'a': 1}]:
        with pytest.raises(ValueError):
            expand_grid(bad)


def test_overrides_set_nested_keys_without_mutating_the_base():
    base = {'training': {'learning_rate': 3e-4}, 'architecture': {'width': 64}}
    result = apply_overrides(base, {'training.learning_rate': 1e-3, 'architecture.hidden': 128, 'seeds': [1]})
    assert result == {'training': {'learning_rate': 1e-3}, 'architecture': {'width': 64, 'hidden': 128}, 'seeds': [1]}
    assert base['training']['learning_rate'] == 3e-4 and 'hidden' not in base['architecture']
    with pytest.raises(ValueError):
        apply_overrides({'training': 5}, {'training.learning_rate': 1.})


def test_selection_direction_and_tie_breaks():
    rows = [dict(trial=0, MAE=2.1, RMSE=2.7), dict(trial=1, MAE=2.0, RMSE=2.9), dict(trial=2, MAE=2.0, RMSE=2.8)]
    assert select_best(rows, 'MAE')['trial'] == 2
    rows = [dict(trial=0, macro_F1=.7, ROC_AUC=.8), dict(trial=1, macro_F1=.75, ROC_AUC=.7),
            dict(trial=2, macro_F1=.75, ROC_AUC=.85)]
    assert select_best(rows, 'macro_F1')['trial'] == 2
    assert select_best([dict(trial=0, MAE=1.), dict(trial=1, MAE=1.)], 'MAE')['trial'] == 0
    with pytest.raises(ValueError):
        select_best([], 'MAE')


def neural_config(source, embeddings, output, **extra):
    return dict(data=str(source), embeddings=str(embeddings), output=str(output), kind='attention',
                task='regression', representation='answers', pooling=['mean_pool'], seeds=[42],
                development_only=True, device='cpu',
                architecture={'width': 8, 'layers': 1, 'heads': 2, 'dropout': 0.1, 'hidden': 5},
                training={'batch_size': 8, 'max_epochs': 1, 'patience': 1, 'threads': 1}, **extra)


@pytest.mark.parametrize('feature_set', ['none', 'current_history'])
def test_language_only_and_combined_neural_runs(tmp_path, monkeypatch, feature_set):
    torch = pytest.importorskip('torch')
    from models.train import main
    source, embeddings, _ = run_fixture(tmp_path)
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(neural_config(source, embeddings, tmp_path / 'run',
                                             statistics_feature_set=feature_set)))
    monkeypatch.setattr(sys, 'argv', ['train', '--config', str(path)])
    main()
    assert set(pd.read_csv(tmp_path / 'run' / 'predictions.csv').split) == {'train', 'validation'}
    state = torch.load(tmp_path / 'run' / 'mean_pool_42.pt')
    assert (state['stats_dim'] == 0) == (feature_set == 'none')
    assert state['state_dict']['head.0.weight'].shape == (5, 8 + state['stats_dim'])


def test_language_only_statistics_are_rejected_for_linear_recipes(tmp_path, monkeypatch):
    from models.train import main
    source, embeddings, _ = run_fixture(tmp_path)
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(dict(data=str(source), output=str(tmp_path / 'run'), kind='linear',
                                    task='regression', development_only=True, models=['statistics'],
                                    statistics_feature_set='none')))
    monkeypatch.setattr(sys, 'argv', ['train', '--config', str(path)])
    with pytest.raises(ValueError, match="'none'"):
        main()
    assert not (tmp_path / 'run').exists()
