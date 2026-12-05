"""Frozen vs. fine-tuned encoder (experiment 5) with a tiny local BERT; no downloads."""
import json
import sys

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip('torch')
transformers = pytest.importorskip('transformers')

from models.finetune import (SegmentEncoder, FineTuneModel, tokenize_interviews, set_trainable,
                             set_modes, trainable_state, validate_config, make_collate)
from tests.modeling.test_history_runs import run_fixture

WORDS = ['a', 'good', 'day', 'how', '?', 'q', 'hit', 'it', 'well', 'today', '.', 'tomorrow', 'i', 'need', 'to']


@pytest.fixture
def tiny_encoder(tmp_path):
    vocab = tmp_path / 'vocab.txt'
    vocab.write_text('\n'.join(['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]'] + WORDS) + '\n')
    tokenizer = transformers.BertTokenizerFast(vocab_file=str(vocab))

    def build():
        torch.manual_seed(0)
        config = transformers.BertConfig(vocab_size=5 + len(WORDS), hidden_size=16, num_hidden_layers=3,
                                         num_attention_heads=2, intermediate_size=32, max_position_embeddings=64)
        return SegmentEncoder(transformers.BertModel(config), tokenizer)
    return build


def test_tokenization_caps_segments_and_counts_truncation(tiny_encoder):
    encoder = tiny_encoder()
    long = ' '.join(['good day'] * 20)
    text = pd.DataFrame({'segments': [
        [{'question': 'how ?', 'answer': long}, {'question': '', 'answer': ''}, {'question': 'q', 'answer': 'hit it'}],
        [{'question': 'q', 'answer': f'a {i}'} for i in range(5)]]})
    rows, summary = tokenize_interviews(text, encoder.tokenizer, 'answers', max_segments=3, max_tokens=8)
    assert [len(r['input_ids']) for r in rows] == [2, 3]
    assert all(len(ids) <= 8 for r in rows for ids in r['input_ids'])
    assert summary == dict(interviews=2, segments=7, segments_kept=5, interviews_capped=1,
                           segments_truncated=1, max_segments=3, max_tokens=8)
    qa, _ = tokenize_interviews(text, encoder.tokenizer, 'qa', max_segments=3, max_tokens=8)
    assert qa[0]['token_type_ids'][1] != [0] * len(qa[0]['token_type_ids'][1])


def test_only_top_layers_train(tiny_encoder):
    encoder = tiny_encoder()
    set_trainable(encoder, 1)
    trainable = {n for n, p in encoder.named_parameters() if p.requires_grad}
    assert trainable and all(n.startswith('bert.encoder.layer.2.') for n in trainable)
    set_trainable(encoder, 0)
    assert not any(p.requires_grad for p in encoder.parameters())
    with pytest.raises(ValueError):
        set_trainable(encoder, 4)


@pytest.mark.parametrize('layers', [0, 1])
def test_a_training_step_changes_exactly_the_trainable_parameters(tiny_encoder, layers):
    encoder = tiny_encoder()
    set_trainable(encoder, layers)
    model = FineTuneModel(encoder, stats_dim=3, width=8)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    rows, _ = tokenize_interviews(pd.DataFrame({'segments': [
        [{'answer': 'hit it well today .'}, {'answer': 'tomorrow i need to'}], [{'answer': 'a good day'}]]}),
        encoder.tokenizer)
    batch, counts, stats, target, _ = make_collate(encoder.tokenizer)(
        [(rows[i], np.ones(3, np.float32) * i, float(i), i) for i in range(2)])
    set_modes(model, layers, training=True)
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
    torch.nn.functional.mse_loss(model(batch, counts, stats, encoder_grad=bool(layers)), target).backward()
    optimizer.step()
    for name, parameter in model.named_parameters():
        changed = not torch.equal(before[name], parameter.detach())
        if name.startswith('head.'):
            continue  # some head parameters may receive zero gradient; trainability checked below
        expected = layers == 1 and name.startswith('encoder.bert.encoder.layer.2.')
        if not expected:
            assert not changed, name
    if layers:
        assert any(not torch.equal(before[n], p.detach()) for n, p in model.named_parameters()
                   if n.startswith('encoder.bert.encoder.layer.2.'))
    assert any(not torch.equal(before[n], p.detach()) for n, p in model.named_parameters() if n.startswith('head.'))
    assert set(trainable_state(model)) == {n for n, p in model.named_parameters() if p.requires_grad}


def finetune_config(source, output, task='regression', **extra):
    return dict(data=str(source), output=str(output), kind='finetune', task=task, development_only=True,
                statistics_feature_set='current_history', representation='answers', train_layers=[0, 1],
                seeds=[42], max_segments=4, max_tokens=16, device='cpu',
                architecture={'width': 8, 'dropout': 0.1},
                training={'batch_size': 6, 'max_epochs': 2, 'patience': 1, 'threads': 1}, **extra)


@pytest.mark.parametrize('task', ['regression', 'classification'])
def test_end_to_end_development_run(tmp_path, monkeypatch, tiny_encoder, task):
    import models.finetune
    from models.train import main
    monkeypatch.setattr(models.finetune, 'load_encoder', tiny_encoder)
    source, _, _ = run_fixture(tmp_path)
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(finetune_config(source, tmp_path / 'run', task)))
    monkeypatch.setattr(sys, 'argv', ['train', '--config', str(path)])
    main()
    predictions = pd.read_csv(tmp_path / 'run' / 'predictions.csv')
    assert set(predictions.split) == {'train', 'validation'}
    assert not predictions.interview_id.str.contains('HELDOUT_SENTINEL').any()
    metadata = json.loads((tmp_path / 'run' / 'metadata.json').read_text())
    assert set(metadata['runs']) == {'frozen_42', 'finetune_top1_42'}
    assert metadata['runs']['frozen_42']['trainable_encoder_parameters'] == 0
    assert metadata['runs']['finetune_top1_42']['trainable_encoder_parameters'] > 0
    assert set(metadata['seed_summary']) == {'frozen', 'finetune_top1'}
    assert metadata['tokenization']['max_tokens'] == 16 and metadata['hardware']['device'] == 'cpu'
    frozen = torch.load(tmp_path / 'run' / 'frozen_42.pt')['trainable_state']
    tuned = torch.load(tmp_path / 'run' / 'finetune_top1_42.pt')['trainable_state']
    assert all(k.startswith('head.') for k in frozen)
    assert any(k.startswith('encoder.bert.encoder.layer.2.') for k in tuned)
    assert not any(k.startswith(('encoder.bert.embeddings', 'encoder.bert.encoder.layer.0.')) for k in tuned)


def test_cpu_runs_are_deterministic_per_seed(tmp_path, tiny_encoder):
    from models.finetune import train_finetune
    source, _, _ = run_fixture(tmp_path)
    outputs = []
    for name in ['a', 'b']:
        output = tmp_path / name
        output.mkdir()
        train_finetune(finetune_config(source, output), output, encoder_loader=tiny_encoder)
        outputs.append(pd.read_csv(output / 'predictions.csv'))
    pd.testing.assert_frame_equal(*outputs)


def test_unsupported_options_fail_before_creating_a_run(tmp_path, monkeypatch):
    from models.train import main
    source, _, _ = run_fixture(tmp_path)
    with pytest.raises(ValueError, match='shuffle'):
        validate_config(dict(shuffle_scope='event_round'))
    for bad in [dict(train_layers=[]), dict(train_layers=[2, 2]), dict(train_layers=[-1]),
                dict(representation='forward'), dict(max_tokens=0)]:
        with pytest.raises(ValueError):
            validate_config(bad)
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(finetune_config(source, tmp_path / 'run')))
    monkeypatch.setattr(sys, 'argv', ['train', '--config', str(path), '--shuffle-scope', 'event_round'])
    with pytest.raises(ValueError, match='shuffle'):
        main()
    assert not (tmp_path / 'run').exists()
