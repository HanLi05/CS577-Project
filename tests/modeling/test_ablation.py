"""Saved-model analysis must preserve cohort, preprocessing and segment identity."""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.compose import ColumnTransformer

from models.attention import InterviewModel
from models.dataset import sha256
from models.features import statistics_transformer
from models.training import collate
from tests.modeling.test_history_runs import run_fixture


@pytest.fixture
def saved_run(tmp_path):
    torch.set_num_threads(1)
    source, embeddings, data = run_fixture(tmp_path)
    text = pd.read_parquet(source / 'interviews.parquet')
    text['segments'] = [
        [dict(question='Tomorrow?', answer='I feel confident about my game.'),
         dict(question='Today?', answer='My putting was inconsistent on the front nine.'),
         dict(question='Practice?', answer='I worked on my irons at the range.')][:1 if i % 4 == 0 else 3]
        for i in range(len(text))]
    text.to_parquet(source / 'interviews.parquet', index=False)
    offsets = np.r_[0, np.cumsum(text.segments.map(len))]
    vectors = np.random.default_rng(123).normal(size=(offsets[-1], 384)).astype(np.float32)
    np.savez(embeddings / 'answers.npz', ids=data.interview_id.to_numpy(dtype=str),
             vectors=vectors, offsets=offsets,
             mean_vectors=np.stack([vectors[a:b].mean(0) for a, b in zip(offsets[:-1], offsets[1:])]))
    hashes = {name: sha256(source / name) for name in
              ['prediction_dataset.parquet', 'interviews.parquet', 'event_splits.csv', 'manifest.json']}
    (embeddings / 'answers.json').write_text(json.dumps({'input_hashes': hashes}))
    run = tmp_path / 'run'
    run.mkdir()
    config = dict(data=str(source), embeddings=str(embeddings), kind='attention',
                  task='regression', outcome='next', representation='answers',
                  statistics_feature_set='current_history', tournament_filter='all',
                  development_only=True, input_hashes=hashes)
    transform = statistics_transformer('current_history').fit(data[data.split.eq('train')])
    stats = transform.transform(data).astype(np.float32)
    predictions = data[['interview_id', 'event_key', 'stage', 'split']].copy()
    predictions['label'] = data.target
    states = {}
    for pooling in ['attention', 'mean_pool']:
        for seed in [42, 43, 44]:
            torch.manual_seed(seed)
            architecture = dict(width=8, layers=1, heads=2, dropout=0.)
            model = InterviewModel(stats.shape[1], attention=pooling == 'attention', **architecture).eval()
            name = f'{pooling}_{seed}'
            state = dict(state_dict=model.state_dict(), architecture=architecture,
                         stats_dim=stats.shape[1], attention=pooling == 'attention',
                         target_mean=-.75, target_scale=2., threshold=None)
            states[name] = state
            torch.save(state, run / f'{name}.pt')
            batch = collate([(vectors[offsets[i]:offsets[i+1]], stats[i], 0., i)
                             for i in range(len(data))])
            with torch.inference_mode():
                values = model(*batch[:3]) * 2. - .75
            predictions[name + '__prediction'] = values.numpy()
    predictions[predictions.split.ne('test')].to_csv(run / 'predictions.csv', index=False)
    with (run / 'models.pkl').open('wb') as stream:
        pickle.dump(dict(transform=transform, states=states), stream)
    (run / 'config.json').write_text(json.dumps(config))
    (run / 'metadata.json').write_text(json.dumps(dict(config=config, task='regression')))
    return run


def test_load_run_validation_only(saved_run):
    from models.ablation import load_run
    run = load_run(saved_run)
    assert run.data.interview_id.tolist() == [f'validation_{i}' for i in range(12)]
    assert run.text.interview_id.tolist() == run.data.interview_id.tolist()
    assert set(run.data.split) == {'validation'}
    assert run.stats.dtype == np.float32
    assert len(run.models) == 6
    assert [len(v) for v in run.vectors] == [1, 3, 3, 3] * 3
    assert len(run.hashes) >= 15


def test_verify_full_reproduces_saved_predictions(saved_run):
    from models.ablation import load_run, verify_full
    run = load_run(saved_run)
    verified = verify_full(run)
    assert len(verified) == 72
    assert verified.absolute_difference.max() <= 1e-5
    run.saved.loc[0, 'attention_42__prediction'] += .01
    with pytest.raises(ValueError, match='reproduc'):
        verify_full(run)


@pytest.mark.parametrize('corruption', ['cache_order', 'snapshot', 'segment_count', 'label'])
def test_load_run_rejects_reordered_ids_or_changed_hash(saved_run, corruption):
    from models.ablation import load_run
    config = json.loads((saved_run / 'config.json').read_text())
    cache_path = Path(config['embeddings']) / 'answers.npz'
    if corruption in ['cache_order', 'segment_count']:
        with np.load(cache_path) as saved:
            cache = dict(saved)
        if corruption == 'cache_order':
            cache['ids'] = cache['ids'][::-1]
        else:
            cache['offsets'][1] += 1
        np.savez(cache_path, **cache)
    elif corruption == 'snapshot':
        with (Path(config['data']) / 'manifest.json').open('a') as stream:
            stream.write(' ')
    else:
        predictions = pd.read_csv(saved_run / 'predictions.csv')
        predictions.loc[predictions.split.eq('validation'), 'label'] += 1.
        predictions.to_csv(saved_run / 'predictions.csv', index=False)
    with pytest.raises(ValueError, match='order|hash|segment|label'):
        load_run(saved_run)


def test_load_run_never_refits_transform(saved_run, monkeypatch):
    from models.ablation import load_run
    def forbidden(*args, **kwargs):
        raise AssertionError('Analysis must not fit preprocessing')
    monkeypatch.setattr(ColumnTransformer, 'fit', forbidden)
    monkeypatch.setattr(ColumnTransformer, 'fit_transform', forbidden)
    assert load_run(saved_run).stats.shape[0] == 12


@pytest.mark.parametrize('key,value', [('task', 'classification'), ('shuffle_scope', 'event_round'),
                                      ('development_only', False)])
def test_reject_unsupported_runs(saved_run, key, value):
    from models.ablation import load_run
    config = json.loads((saved_run / 'config.json').read_text())
    config[key] = value
    (saved_run / 'config.json').write_text(json.dumps(config))
    with pytest.raises(ValueError):
        load_run(saved_run)


def test_reject_nonfinite_embeddings(saved_run):
    from models.ablation import load_run
    config = json.loads((saved_run / 'config.json').read_text())
    path = Path(config['embeddings']) / 'answers.npz'
    with np.load(path) as saved:
        cache = dict(saved)
    cache['vectors'][0, 0] = np.nan
    np.savez(path, **cache)
    with pytest.raises(ValueError, match='embedding'):
        load_run(saved_run)


def test_top_bottom_and_ties_use_original_indices():
    from models.ablation import deletion_choices
    choices = deletion_choices(np.array([.6, .2, .2]), np.array([10, 8, 5]), 'a')
    assert choices.loc[choices.condition.eq('top'), 'removed_index'].item() == 0
    assert choices.loc[choices.condition.eq('bottom'), 'removed_index'].item() == 1
    assert len(choices) == 43
    assert choices.eligible.all()


def test_random_controls_are_stable_by_id():
    from models.ablation import deletion_choices
    def choices(iid):
        return deletion_choices(np.array([.6, .2, .2]), np.array([10, 8, 5]), iid)
    original = {iid: choices(iid) for iid in ['a', 'b']}
    reordered = {iid: choices(iid) for iid in ['b', 'a']}
    for iid in original:
        pd.testing.assert_frame_equal(original[iid], reordered[iid])
    # Random selections may coincide with the top; the control must not exclude it.
    assert 0 in set(original['a'].loc[original['a'].condition.eq('random'), 'removed_index'])


def test_length_control_marks_degenerate_bin():
    from models.ablation import deletion_choices
    result = deletion_choices(np.array([.6, .2, .2]), np.array([16, 2, 2]), 'a')
    length = result[result.condition.eq('random_length')]
    assert length.removed_index.eq(0).all()
    assert not length.length_informative.any()


def test_singleton_is_unchanged_and_ineligible(saved_run):
    from models.ablation import load_run, deletion_choices, predict
    choices = deletion_choices(np.array([1.]), np.array([5]), 'single')
    assert not choices.eligible.any()
    assert choices.removed_index.isna().all()
    run = load_run(saved_run)
    full, _ = predict(run, 'attention_42', [None] * len(run.data))
    removed = [None if len(v) == 1 else 0 for v in run.vectors]
    altered, _ = predict(run, 'attention_42', removed)
    assert np.isfinite(altered).all()
    np.testing.assert_allclose(full[::4], altered[::4], atol=1e-5, rtol=0)
    with pytest.raises(ValueError, match='segment|mask'):
        predict(run, 'attention_42', [0] * len(run.data))


@pytest.mark.parametrize('name', ['attention_42', 'mean_pool_42'])
def test_interior_deletion_preserves_positions(saved_run, name):
    from models.ablation import load_run, predict
    run = load_run(saved_run)
    removed = [None if len(v) == 1 else 1 for v in run.vectors]
    values, weights = predict(run, name, removed)
    answers, padding, stats, _, _ = collate([(run.vectors[1], run.stats[1], 0., 1)])
    padding[0, 1] = True
    with torch.inference_mode():
        expected = run.models[name](answers, padding, stats) * 2. - .75
    assert values[1] == pytest.approx(expected.item(), abs=1e-5)
    assert weights[1][1] == 0
    run.vectors[1][1] = 10000.
    altered, _ = predict(run, name, removed)
    np.testing.assert_allclose(values, altered, atol=1e-5, rtol=0)


def test_run_ablation_has_matched_masks_and_unchanged_inputs(saved_run):
    from models.ablation import load_run, run_ablation
    run = load_run(saved_run)
    before = [v.copy() for v in run.vectors]
    segments, predictions = run_ablation(run, Path('data/decisions/forward_lexicon_v1.json'), draws=3)
    assert len(predictions) == 12 * 6 * 9
    assert set(predictions.split) == {'validation'}
    assert segments.groupby(['interview_id', 'seed']).weight.sum().between(.99999, 1.00001).all()
    keys = ['interview_id', 'seed', 'condition', 'draw']
    a = predictions[predictions.model.eq('attention')].set_index(keys)
    b = predictions[predictions.model.eq('mean_pool')].set_index(keys)
    pd.testing.assert_series_equal(a.removed_index, b.removed_index)
    pd.testing.assert_series_equal(a.label, b.label)
    assert predictions.loc[~predictions.eligible, 'removed_index'].isna().all()
    for old, new in zip(before, run.vectors):
        np.testing.assert_array_equal(old, new)


def test_cli_exports_auditable_results_and_preserves_inputs(saved_run, tmp_path, monkeypatch):
    import sys
    from models.ablation import main
    original = {str(p): sha256(p) for p in saved_run.parent.rglob('*') if p.is_file()}
    output = tmp_path / 'analysis'
    monkeypatch.setattr(sys, 'argv', ['ablation', '--run', str(saved_run), '--output', str(output)])
    main()
    expected = {'manifest.json', 'segments.csv', 'predictions.csv', 'effects.csv', 'summary.json',
                'cases.csv', 'case_deletions.csv', 'REPORT.md', 'cases.md', 'verification.csv'}
    assert expected == {p.name for p in output.iterdir()}
    manifest = json.loads((output / 'manifest.json').read_text())
    assert manifest['settings']['seeds'] == [42, 43, 44]
    assert manifest['settings']['random_draws'] == 20
    assert manifest['settings']['bootstrap_draws'] == 2000
    assert manifest['max_reproduction_error'] <= 1e-5
    for name, digest in manifest['output_hashes'].items():
        assert sha256(output / name) == digest
    for path, digest in original.items():
        assert sha256(Path(path)) == digest
    for name in ['predictions.csv', 'effects.csv', 'segments.csv', 'cases.csv', 'case_deletions.csv']:
        assert 'HELDOUT_SENTINEL' not in (output / name).read_text()
    predictions = pd.read_csv(output / 'predictions.csv')
    assert len(predictions) == 12 * 6 * 43
    cases = pd.read_csv(output / 'cases.csv')
    deletions = pd.read_csv(output / 'case_deletions.csv')
    assert set(deletions.interview_id) == set(cases.interview_id)
    assert len(deletions) == len(cases) * 3 * 6
    with pytest.raises(FileExistsError):
        main()


def test_cli_reproduction_failure_creates_no_output(saved_run, tmp_path, monkeypatch):
    import sys
    from models.ablation import main
    saved = pd.read_csv(saved_run / 'predictions.csv')
    saved['attention_42__prediction'] += .02
    saved.to_csv(saved_run / 'predictions.csv', index=False)
    output = tmp_path / 'analysis'
    monkeypatch.setattr(sys, 'argv', ['ablation', '--run', str(saved_run), '--output', str(output)])
    with pytest.raises(ValueError, match='reproduc'):
        main()
    assert not output.exists()
