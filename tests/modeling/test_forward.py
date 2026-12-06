"""Forward-looking segment tagging, subsets, linear integration and the blind manual check."""
import json
import sys

import numpy as np
import pandas as pd
import pytest

from models.dataset import sha256
from models.forward import (CATEGORIES, DEFAULT_LEXICON, load_lexicon, tag_segment, tag_interviews,
                            subset_masks, subset_means, subset_names, export_sample, score_sample)
from tests.modeling.test_history_runs import run_fixture

SEGMENTS = [
    {'question': 'How did it go?', 'answer': 'Made a few birdies on the back nine.'},
    {'question': 'And the weekend?', 'answer': 'I just need to keep hitting fairways.'},
    {'question': '', 'answer': ''},  # unusable: no answer, never tagged or encoded
    {'question': 'How is the wrist?', 'answer': 'It’s sore but I’m going to be fine.'},
]


@pytest.fixture(scope='module')
def lexicon():
    return load_lexicon(DEFAULT_LEXICON)


def test_supplied_lexicon_compiles_with_the_proposal_categories(lexicon):
    assert tuple(lexicon['patterns']) == CATEGORIES
    assert lexicon['version'] == 'forward_lexicon_v1' and len(lexicon['sha256']) == 64


def test_tags_use_question_and_answer_with_normalized_apostrophes(lexicon):
    assert tag_segment('How did it go?', 'Made a few birdies on the back nine.', lexicon) == frozenset()
    assert 'upcoming_rounds' in tag_segment('And the weekend?', 'Fine.', lexicon)
    tags = tag_segment('How is the wrist?', 'It’s sore but I’m going to be fine.', lexicon)
    assert {'physical_condition', 'upcoming_rounds'} <= tags
    assert 'upcoming_rounds' in tag_segment('', 'TOMORROW is another day', lexicon)


def test_masks_cover_only_usable_segments(lexicon):
    tags = tag_interviews(pd.DataFrame({'segments': [SEGMENTS]}), lexicon)
    assert len(tags[0]) == 3
    forward = subset_masks(tags, 'forward')[0]
    np.testing.assert_array_equal(forward, [False, True, True])
    np.testing.assert_array_equal(subset_masks(tags, 'nonforward')[0], ~forward)
    np.testing.assert_array_equal(subset_masks(tags, 'minus_physical_condition')[0], [True, True, False])
    with pytest.raises(ValueError):
        subset_masks(tags, 'only_confidence')


def test_random_matched_keeps_forward_counts_deterministically():
    tags = [[frozenset({'strategy'}), frozenset(), frozenset(), frozenset({'confidence'})],
            [frozenset()] * 3, [frozenset({'preparation'})]]
    masks = subset_masks(tags, 'random_matched', seed=5)
    assert [int(m.sum()) for m in masks] == [2, 0, 1]
    again = subset_masks(tags, 'random_matched', seed=5)
    assert all(np.array_equal(a, b) for a, b in zip(masks, again))


def test_subset_means_handle_empty_subsets_and_reject_misalignment():
    vectors = [np.array([[1., 1.], [3., 3.]]), np.array([[5., 5.]])]
    means = subset_means(vectors, [np.array([True, True]), np.array([False])])
    np.testing.assert_array_equal(means, [[2., 2.], [0., 0.]])
    with pytest.raises(ValueError, match='segment count'):
        subset_means(vectors, [np.array([True]), np.array([False])])


def test_subset_names_include_each_category_ablation():
    assert subset_names()[:3] == ['forward', 'nonforward', 'random_matched']
    assert {f'minus_{c}' for c in CATEGORIES} <= set(subset_names())


def multi_segment_fixture(tmp_path):
    """Run fixture with three usable segments per interview and a matching segment cache."""
    source, embeddings, data = run_fixture(tmp_path)
    texts = pd.read_parquet(source / 'interviews.parquet')
    answers = ['Hit it well today.', 'Tomorrow I need to keep it in play.', 'My back is sore after practice.']
    texts['segments'] = [[{'question': 'Q?', 'answer': f'{a} r{i}'} for a in answers[:(1 + i % 3)]] +
                         ([{'question': '', 'answer': ''}]) for i in range(len(texts))]
    texts.to_parquet(source / 'interviews.parquet', index=False)
    counts = np.array([1 + i % 3 for i in range(len(texts))])
    rng = np.random.default_rng(1)
    vectors = rng.normal(size=(counts.sum(), 384)).astype(np.float32)
    offsets = np.r_[0, np.cumsum(counts)]
    means = np.stack([vectors[a:b].mean(0) for a, b in zip(offsets[:-1], offsets[1:])])
    np.savez(embeddings / 'answers.npz', ids=data.interview_id.to_numpy(dtype=str), vectors=vectors,
             offsets=offsets, mean_vectors=means)
    metadata = {'input_hashes': {n: sha256(source / n) for n in
                                 ['prediction_dataset.parquet', 'interviews.parquet', 'event_splits.csv']}}
    (embeddings / 'answers.json').write_text(json.dumps(metadata))
    return source, embeddings


@pytest.mark.parametrize('task', ['regression', 'classification'])
def test_linear_run_fits_subset_models_without_changing_full_models(tmp_path, monkeypatch, task):
    from models.train import main
    source, embeddings = multi_segment_fixture(tmp_path)
    base = dict(data=str(source), embeddings=str(embeddings), kind='linear', task=task,
                development_only=True, statistics_feature_set='current_history', alphas=[1.], Cs=[1.])
    full_models = ['statistics', 'tfidf_qa', 'bert_answers', 'combined_bert_answers']
    subset_models = ['tfidf_qa@forward', 'bert_answers@forward', 'combined_bert_answers@nonforward',
                     'bert_answers@random_matched', 'tfidf_qa@minus_upcoming_rounds']
    outputs = {}
    for name, models in [('full', full_models), ('subsets', full_models + subset_models)]:
        path = tmp_path / f'{name}.json'
        path.write_text(json.dumps(dict(base, models=models, output=str(tmp_path / name))))
        monkeypatch.setattr(sys, 'argv', ['train', '--config', str(path)])
        main()
        outputs[name] = (pd.read_csv(tmp_path / name / 'predictions.csv'),
                         json.loads((tmp_path / name / 'metadata.json').read_text()),
                         (tmp_path / name / 'REPORT.md').read_text())
    full, subsets = outputs['full'], outputs['subsets']
    column = 'prediction' if task == 'regression' else 'probability'
    for model in full_models:
        np.testing.assert_allclose(full[0][f'{model}__{column}'], subsets[0][f'{model}__{column}'])
    for model in subset_models:
        assert subsets[0][f'{model}__{column}'].notna().all()
    assert set(subsets[0].split) == {'train', 'validation'}
    segments = subsets[1]['segment_subsets']
    assert full[1]['segment_subsets'] is None
    assert segments['lexicon'] == 'forward_lexicon_v1'
    cover = segments['training_coverage']
    # Training rows are fixture rows 0-11; classification drops pre-tournament rows (i % 4 == 0).
    rows = [i for i in range(12) if task == 'regression' or i % 4]
    assert cover['interviews'] == len(rows)
    assert cover['segments'] == sum(1 + i % 3 for i in rows)
    # Rows with one segment contain only the plain first answer, so their forward subset is empty.
    assert cover['subsets']['forward']['empty_interviews'] == sum(i % 3 == 0 for i in rows)
    assert 'Segment subsets (forward_lexicon_v1' in subsets[2]


def test_unknown_subset_fails_before_creating_a_run(tmp_path, monkeypatch):
    from models.train import main
    source, embeddings = multi_segment_fixture(tmp_path)
    path = tmp_path / 'bad.json'
    path.write_text(json.dumps(dict(data=str(source), embeddings=str(embeddings), kind='linear',
                                    task='regression', development_only=True, alphas=[1.],
                                    models=['tfidf_qa@everything'], output=str(tmp_path / 'bad'))))
    monkeypatch.setattr(sys, 'argv', ['train', '--config', str(path)])
    with pytest.raises(ValueError, match='Unknown segment subsets'):
        main()
    assert not (tmp_path / 'bad').exists()


def test_event_round_shuffle_moves_segment_vectors_with_text(tmp_path, monkeypatch):
    from models.train import main
    source, embeddings = multi_segment_fixture(tmp_path)
    path = tmp_path / 'shuffle.json'
    path.write_text(json.dumps(dict(data=str(source), embeddings=str(embeddings), kind='linear',
                                    task='regression', development_only=True, alphas=[1.],
                                    models=['bert_answers@forward'], output=str(tmp_path / 'shuffle'))))
    monkeypatch.setattr(sys, 'argv', ['train', '--config', str(path), '--shuffle-scope', 'event_round'])
    main()  # misaligned text/vectors would raise a segment-count error
    metadata = json.loads((tmp_path / 'shuffle' / 'metadata.json').read_text())
    assert metadata['language_shuffle']['scope'] == 'event_round'


def test_blind_sample_hides_tags_and_scores_round_trip(tmp_path):
    source, _ = multi_segment_fixture(tmp_path)
    sample = export_sample(source, tmp_path / 'sample', per_stratum=2, seed=3)
    blind = pd.read_csv(sample / 'annotate_me.csv', dtype={'sample_id': str})
    key = pd.read_csv(sample / 'predicted_key.csv', dtype={'sample_id': str})
    assert list(blind.columns[-6:]) == list(CATEGORIES) + ['notes']
    assert blind[list(CATEGORIES)].isna().all().all()
    assert blind.interview_id.str.startswith('train_').all()
    assert len(blind) == len(key) and not blind.duplicated(['interview_id', 'segment_index']).any()
    with pytest.raises(FileExistsError):
        export_sample(source, tmp_path / 'sample', per_stratum=2)
    with pytest.raises(ValueError, match='0 or 1'):
        score_sample(sample / 'annotate_me.csv', sample / 'predicted_key.csv')
    perfect = blind.copy()
    perfect[list(CATEGORIES)] = key[list(CATEGORIES)].to_numpy()
    perfect.to_csv(tmp_path / 'done.csv', index=False)
    result = score_sample(tmp_path / 'done.csv', sample / 'predicted_key.csv')
    assert result['segments'] == len(key)
    any_forward = result['metrics']['any_forward']
    assert any_forward['precision'] == 1. and any_forward['recall'] == 1.
    flipped = perfect.copy()
    flipped['upcoming_rounds'] = 1 - flipped['upcoming_rounds']
    flipped.to_csv(tmp_path / 'flipped.csv', index=False)
    worse = score_sample(tmp_path / 'flipped.csv', sample / 'predicted_key.csv')['metrics']['upcoming_rounds']
    assert worse['F1'] in (None, 0.)


def test_interactive_annotation_is_resumable_and_scores(tmp_path):
    from models.forward import annotate, parse_labels
    assert parse_labels('cu # unsure')[0]['upcoming_rounds'] == 1 and parse_labels('cu # unsure')[1] == 'unsure'
    assert sum(parse_labels('-')[0].values()) == 0
    with pytest.raises(ValueError):
        parse_labels('xz')
    source, _ = multi_segment_fixture(tmp_path)
    sample = export_sample(source, tmp_path / 'sample', per_stratum=2, seed=3)
    total = len(pd.read_csv(sample / 'annotate_me.csv'))
    replies = iter(['zz', 'cu # odd one', 'b', 'p', 'q'])  # bad input, label, go back, relabel, quit
    shown = []
    assert annotate(sample, ask=lambda _: next(replies), show=shown.append) == total - 1
    saved = pd.read_csv(sample / 'annotate_me.csv', dtype={'sample_id': str}, keep_default_na=False)
    assert str(saved.loc[0, 'physical_condition']) == '1' and str(saved.loc[0, 'upcoming_rounds']) == '0'
    assert saved.loc[0, 'notes'] == 'odd one' and not any('predicted' in str(s) for s in shown[1:])
    remaining = iter(['-'] * (total - 1))
    assert annotate(sample, ask=lambda _: next(remaining), show=shown.append) == 0
    result = score_sample(sample / 'annotate_me.csv', sample / 'predicted_key.csv')
    assert result['segments'] == total
