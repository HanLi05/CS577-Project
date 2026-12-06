"""The final-test guard: frozen hashes, one-time runs and the two-population summary."""
import json

import numpy as np
import pandas as pd
import pytest

from models import final_test
from tests.modeling.test_history_runs import run_fixture


def write_config(directory, name, **values):
    path = directory / name
    path.write_text(json.dumps(values))
    return path


def test_freeze_requires_final_configs_and_never_overwrites(tmp_path):
    configs = tmp_path / 'final'
    configs.mkdir()
    write_config(configs, 'dev.json', development_only=True, output='x')
    with pytest.raises(ValueError, match='development_only false'):
        final_test.freeze(configs)
    write_config(configs, 'dev.json', development_only=False, output=str(tmp_path / 'out'))
    frozen = json.loads(final_test.freeze(configs, note='n').read_text())
    assert set(frozen['configs']) == {'dev.json'} and len(frozen['configs']['dev.json']['sha256']) == 64
    with pytest.raises(FileExistsError):
        final_test.freeze(configs)


def test_run_checks_hashes_and_runs_each_config_once(tmp_path):
    configs, output = tmp_path / 'final', tmp_path / 'final_out'
    configs.mkdir()
    run_dir = tmp_path / 'run_a'
    write_config(configs, 'a.json', development_only=False, output=str(run_dir))
    final_test.freeze(configs)
    calls = []

    def crash(path):
        run_dir.mkdir()  # setup files only, no test output yet
        raise RuntimeError('crash')

    with pytest.raises(RuntimeError):
        final_test.run(configs, output, train=crash)
    assert final_test.read_lock(output)['a.json']['status'] == 'started'

    def train(path):
        calls.append(path.name)
        run_dir.mkdir()
        (run_dir / 'predictions.csv').write_text('x')

    assert final_test.run(configs, output, train=train) == ['a.json']  # crash before output may retry
    lock = final_test.read_lock(output)['a.json']
    assert lock['status'] == 'completed' and lock['attempts'] == 2
    assert any(p.name.startswith('run_a_failed_') for p in tmp_path.iterdir())
    assert final_test.run(configs, output, train=train) == [] and calls == ['a.json']
    (output / 'LOCK.json').unlink()  # even without a lock, existing test output blocks a rerun
    with pytest.raises(ValueError, match='never repeated'):
        final_test.run(configs, output, train=train)
    write_config(configs, 'a.json', development_only=False, output=str(run_dir), changed=True)
    with pytest.raises(ValueError, match='changed after freezing'):
        final_test.run(configs, output, train=train)
    with pytest.raises(ValueError, match='Not frozen'):
        final_test.run(configs, output, only=['b.json'], train=train)


def test_end_to_end_linear_final_run_and_summary(tmp_path):
    source, embeddings, _ = run_fixture(tmp_path)
    configs, output = tmp_path / 'final', tmp_path / 'final_out'
    configs.mkdir()
    for task in ['regression', 'classification']:
        write_config(configs, f'linear_{task}.json', data=str(source), embeddings=str(embeddings),
                     kind='linear', task=task, development_only=False, statistics_feature_set='current_history',
                     models=['statistics', 'tfidf_qa', 'combined_tfidf_qa'], alphas=[1.], Cs=[1.],
                     output=str(tmp_path / f'run_{task}'))
    final_test.freeze(configs)

    def train(path):
        import sys
        from models.train import main
        argv, sys.argv = sys.argv, ['train', '--config', str(path)]
        try:
            main()
        finally:
            sys.argv = argv

    final_test.run(configs, output, train=train)
    summary = final_test.summarize(output, draws=50)
    regression = summary['tasks']['regression']['all_test']
    assert regression['events'] == 1 and set(regression['models']) == {'mean', 'median', 'statistics',
                                                                       'tfidf_qa', 'combined_tfidf_qa'}
    assert 'unseen_2021_plus' not in summary['tasks']['regression']  # fixture rows are all 2015
    pair = {(p['candidate'], p['baseline']): p for p in regression['paired']}
    assert ('combined_tfidf_qa', 'statistics') in pair and ('statistics', 'mean') in pair
    assert 'majority' in summary['tasks']['classification']['all_test']['models']
    assert '## regression: all_test' in (output / 'summary.md').read_text()


def test_summary_groups_seeds_and_splits_unseen_events(tmp_path):
    rng = np.random.default_rng(0)
    rows = [dict(interview_id=f'i{e}_{k}', event_key=f'{year}:E{e}', stage='post', split='test')
            for e, year in enumerate([2016, 2018, 2021, 2022, 2024]) for k in range(20)]
    frame = pd.DataFrame(rows)
    frame['label'] = rng.normal(size=len(frame))
    frame['mean__prediction'] = 0.
    for seed in [42, 43]:
        frame[f'mean_pool_{seed}__prediction'] = frame.label + rng.normal(scale=.5, size=len(frame))
    data = tmp_path / 'data'
    data.mkdir()
    frame.assign(year=frame.event_key.str[:4].astype(int))[['interview_id', 'year']].to_parquet(
        data / 'prediction_dataset.parquet')
    run_dir = tmp_path / 'run'
    run_dir.mkdir()
    frame.to_csv(run_dir / 'predictions.csv', index=False)
    (run_dir / 'config.json').write_text(json.dumps(dict(task='regression', development_only=False, data=str(data))))
    output = tmp_path / 'out'
    final_test.write_lock(output, {'mlp.json': dict(status='completed', output=str(run_dir))})
    result = final_test.summarize_task(output, 'regression', draws=200)
    assert result['all_test']['events'] == 5 and result['unseen_2021_plus']['events'] == 3
    model = result['all_test']['models']['mean_pool']
    assert model['seeds'] == 2 and model['MAE']['sd'] >= 0
    lo, hi = model['interval_95']
    assert lo <= model['MAE']['mean'] <= hi + 0.05
    paired = {(p['candidate'], p['baseline']): p for p in result['all_test']['paired']}
    assert paired[('mean_pool', 'mean')]['difference'] < 0  # informative predictions beat the constant
    assert not any(p['baseline'] == 'statistics' for p in result['all_test']['paired'])  # no statistics run here
