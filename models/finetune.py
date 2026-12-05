"""Frozen versus fine-tuned MiniLM under one mean-pooling interview head (proposal experiment 5).

Every condition encodes the same truncated segments with MiniLM's own sentence pipeline
(token mean pooling, then L2 normalization) and feeds them to InterviewModel(attention=False)
with the same statistics. Conditions differ only in how many top encoder layers train.
"""
import copy
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import mean_absolute_error, roc_auc_score

from .attention import InterviewModel
from .dataset import prepare_task_data as prepare_data
from .device import resolve_device, describe_device
from .evaluate import write_run
from .features import statistics_transformer
from .forward import usable_segments
from .linear import choose_threshold

DEFAULTS = dict(train_layers=[0, 2], max_segments=16, max_tokens=128)
TRAINING_DEFAULTS = dict(learning_rate=3e-4, encoder_learning_rate=2e-5, weight_decay=1e-3, batch_size=16,
                         max_epochs=8, patience=2, warmup_fraction=0.1)


class SegmentEncoder(nn.Module):
    """BERT -> attention-masked token mean -> L2 normalization (all-MiniLM-L6-v2's pipeline)."""

    def __init__(self, bert, tokenizer):
        super().__init__()
        self.bert, self.tokenizer = bert, tokenizer

    @property
    def layers(self):
        return self.bert.encoder.layer

    @property
    def dimension(self):
        return self.bert.config.hidden_size

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        hidden = self.bert(input_ids=input_ids, attention_mask=attention_mask,
                           token_type_ids=token_type_ids).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        return F.normalize((hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9), dim=-1)


def load_encoder():
    """The pinned frozen-study checkpoint; tests replace this with a tiny local model."""
    os.environ['HF_HOME'] = str(Path('outputs/huggingface').resolve())
    os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
    from sentence_transformers import SentenceTransformer
    from .text_encoder import MODEL, REVISION
    model = SentenceTransformer(MODEL, revision=REVISION, device='cpu')
    return SegmentEncoder(model[0].auto_model, model[0].tokenizer)


def condition_name(layers):
    return 'frozen' if layers == 0 else f'finetune_top{layers}'


def set_trainable(encoder, layers):
    """Only the top `layers` transformer layers train; embeddings and lower layers never do."""
    if not 0 <= layers <= len(encoder.layers):
        raise ValueError(f'train_layers must be between 0 and {len(encoder.layers)}')
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    for layer in (encoder.layers[len(encoder.layers) - layers:] if layers else []):
        for parameter in layer.parameters():
            parameter.requires_grad_(True)


def set_modes(model, layers, training):
    """Dropout is active only in trainable layers and the head, so frozen layers are deterministic."""
    model.eval()
    if training:
        model.head.train()
        for layer in (model.encoder.layers[len(model.encoder.layers) - layers:] if layers else []):
            layer.train()


def tokenize_interviews(text, tokenizer, representation='answers', max_segments=16, max_tokens=128):
    """Per-interview token lists for the first `max_segments` usable segments, each truncated."""
    if representation not in ('answers', 'qa'):
        raise ValueError('representation must be answers or qa')
    rows = []
    summary = dict(interviews=len(text), segments=0, segments_kept=0, interviews_capped=0,
                   segments_truncated=0, max_segments=max_segments, max_tokens=max_tokens)
    for segments in text.segments:
        usable = usable_segments(segments)
        if not usable:
            raise ValueError('Interview has no player answers')
        summary['segments'] += len(usable)
        summary['interviews_capped'] += len(usable) > max_segments
        usable = usable[:max_segments]
        summary['segments_kept'] += len(usable)
        answers = [s['answer'].strip() for s in usable]
        if representation == 'answers':
            encoded = tokenizer(answers, truncation=True, max_length=max_tokens)
            lengths = [len(i) for i in tokenizer(answers, add_special_tokens=True, verbose=False)['input_ids']]
        else:
            questions = [s.get('question', '').strip() for s in usable]
            encoded = tokenizer(questions, answers, truncation='longest_first', max_length=max_tokens)
            lengths = [len(i) for i in tokenizer(questions, answers, verbose=False)['input_ids']]
        summary['segments_truncated'] += sum(length > max_tokens for length in lengths)
        rows.append({key: encoded[key] for key in ('input_ids', 'token_type_ids') if key in encoded})
    return rows, summary


class Interviews(Dataset):
    def __init__(self, indices, tokens, stats, targets):
        self.indices, self.tokens, self.stats, self.targets = indices, tokens, stats, targets

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i = self.indices[index]
        return self.tokens[i], self.stats[i], self.targets[i], i


def make_collate(tokenizer):
    def collate(rows):
        flat = [{key: values[k] for key, values in tokens.items()}
                for tokens, _, _, _ in rows for k in range(len(tokens['input_ids']))]
        batch = tokenizer.pad(flat, padding=True, return_tensors='pt')
        counts = torch.tensor([len(tokens['input_ids']) for tokens, _, _, _ in rows])
        return (dict(batch), counts, torch.tensor(np.stack([r[1] for r in rows])),
                torch.tensor([r[2] for r in rows], dtype=torch.float32), np.array([r[3] for r in rows]))
    return collate


class FineTuneModel(nn.Module):
    def __init__(self, encoder, stats_dim, width=64, dropout=0.1):
        super().__init__()
        self.encoder = encoder
        self.head = InterviewModel(stats_dim, attention=False, width=width, dropout=dropout,
                                   input_dim=encoder.dimension)

    def forward(self, batch, counts, stats, encoder_grad=True):
        with torch.set_grad_enabled(encoder_grad and torch.is_grad_enabled()):
            vectors = self.encoder(**batch)
        length = int(counts.max())
        segments = vectors.new_zeros(len(counts), length, vectors.shape[1])
        padding = torch.ones(len(counts), length, dtype=torch.bool, device=vectors.device)
        start = 0
        for row, count in enumerate(counts.tolist()):
            segments[row, :count] = vectors[start:start + count]
            padding[row, :count] = False
            start += count
        return self.head(segments.float(), padding, stats)


def trainable_state(model):
    return {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}


def restore_state(model, state):
    parameters = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in state.items():
            parameters[name].copy_(value)


def validate_config(config):
    from .train import shuffle_settings
    if shuffle_settings(config)[0] != 'none':
        raise ValueError('Language shuffles are not supported for fine-tuning recipes')
    layers = config.get('train_layers', DEFAULTS['train_layers'])
    if not layers or any(not isinstance(n, int) or n < 0 for n in layers) or len(set(layers)) != len(layers):
        raise ValueError('train_layers must be distinct non-negative integers')
    if config.get('representation', 'answers') not in ('answers', 'qa'):
        raise ValueError('representation must be answers or qa')
    for key in ('max_segments', 'max_tokens'):
        if int(config.get(key, DEFAULTS[key])) < 1:
            raise ValueError(f'{key} must be positive')


def train_finetune(config, output, encoder_loader=None):
    from .screening import freeze_screening
    validate_config(config)
    config = freeze_screening(config)
    full, data, text, keep, y = prepare_data(config)
    device = resolve_device(config.get('device', 'auto'))
    torch.set_num_threads(config.get('threads', 4))
    print(f'Fine-tuning on {device}', flush=True)
    base = (encoder_loader or load_encoder)()
    initial = copy.deepcopy(base.state_dict())
    tokenizer = base.tokenizer
    tokens, truncation = tokenize_interviews(
        text, tokenizer, config.get('representation', 'answers'),
        int(config.get('max_segments', DEFAULTS['max_segments'])),
        int(config.get('max_tokens', DEFAULTS['max_tokens'])))
    print(f'Tokenized: {truncation}', flush=True)
    train_rows = data.split.eq('train').to_numpy()
    validation_rows = data.split.eq('validation').to_numpy()
    transform = statistics_transformer(config.get('statistics_feature_set', 'current')).fit(data.loc[train_rows])
    stats = transform.transform(data).astype(np.float32)
    regression = config['task'] == 'regression'
    target_mean = float(y[train_rows].mean()) if regression else 0.
    target_scale = float(y[train_rows].std()) if regression else 1.
    if target_scale <= 0:
        raise ValueError('Target training variance must be positive')
    targets = ((y - target_mean) / target_scale).astype(np.float32)
    train_ids, val_ids = np.flatnonzero(train_rows), np.flatnonzero(validation_rows)
    training = {**TRAINING_DEFAULTS, **config.get('training', {})}
    architecture = config.get('architecture', {})
    autocast = dict(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda')
    collate = make_collate(tokenizer)

    def loader(ids, shuffle=False, seed=42):
        return DataLoader(Interviews(ids, tokens, stats, targets), batch_size=training['batch_size'],
                          shuffle=shuffle, collate_fn=collate, num_workers=0,
                          generator=torch.Generator().manual_seed(seed))

    def move(batch, counts, numeric):
        return {k: v.to(device) for k, v in batch.items()}, counts, numeric.to(device)

    def predict(model, batches):
        model.eval()
        ids, values = [], []
        with torch.inference_mode(), torch.autocast(**autocast):
            for batch, counts, numeric, _, index in batches:
                prediction = model(*move(batch, counts, numeric), encoder_grad=False).float()
                prediction = prediction * target_scale + target_mean if regression else torch.sigmoid(prediction)
                ids.extend(index.tolist())
                values.extend(prediction.cpu().numpy().tolist())
        return np.array(ids), np.array(values)

    predictions = data[['interview_id', 'event_key', 'stage', 'split']].copy()
    predictions['label'] = y
    states, histories, thresholds, run_records = {}, {}, {}, {}
    for layers in config.get('train_layers', DEFAULTS['train_layers']):
        name_prefix = condition_name(layers)
        for seed in config.get('seeds', [42, 43, 44]):
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if device.type == 'cuda':
                torch.cuda.manual_seed_all(seed)
            base.load_state_dict(initial)
            set_trainable(base, layers)
            model = FineTuneModel(base, stats.shape[1], width=architecture.get('width', 64),
                                  dropout=architecture.get('dropout', 0.1)).to(device)
            encoder_parameters = [p for p in model.encoder.parameters() if p.requires_grad]
            groups = [dict(params=list(model.head.parameters()), lr=training['learning_rate'])]
            if encoder_parameters:
                groups.append(dict(params=encoder_parameters, lr=training['encoder_learning_rate']))
            optimizer = torch.optim.AdamW(groups, weight_decay=training['weight_decay'])
            train_loader = loader(train_ids, True, seed)
            warmup = max(1, int(training['warmup_fraction'] * len(train_loader) * training['max_epochs']))
            schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1., (step + 1) / warmup))
            best, stale, history, started = None, 0, [], time.monotonic()
            for epoch in range(1, training['max_epochs'] + 1):
                set_modes(model, layers, training=True)
                total, count = 0., 0
                for batch, counts, numeric, target, _ in train_loader:
                    batch, counts, numeric = move(batch, counts, numeric)
                    target = target.to(device)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(**autocast):
                        prediction = model(batch, counts, numeric, encoder_grad=bool(layers)).float()
                    loss = (F.mse_loss(prediction, target) if regression else
                            F.binary_cross_entropy_with_logits(prediction, target))
                    if not torch.isfinite(loss):
                        raise ValueError('Nonfinite training loss')
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([p for g in groups for p in g['params']], 1.)
                    optimizer.step()
                    schedule.step()
                    total += float(loss.detach()) * len(target)
                    count += len(target)
                ids, values = predict(model, loader(val_ids))
                actual = targets[ids] * target_scale + target_mean if regression else targets[ids]
                if regression:
                    score, threshold = float(mean_absolute_error(actual, values)), None
                    rank = (-score,)
                    improved = best is None or score < -best[0][0] - 1e-4
                else:
                    score, threshold = choose_threshold(actual, values)
                    rank = (score, float(roc_auc_score(actual, values)))
                    improved = best is None or rank > best[0]
                history.append(dict(epoch=epoch, train_loss=total / count, validation_score=score,
                                    threshold=threshold, seconds=time.monotonic() - started))
                print(f'{name_prefix} seed={seed} epoch={epoch} validation={score:.4f} '
                      f'({time.monotonic() - started:.0f}s)', flush=True)
                if improved:
                    best, stale = (rank, trainable_state(model), threshold, epoch), 0
                else:
                    stale += 1
                if stale >= training['patience']:
                    break
            restore_state(model, best[1])
            ids, values = predict(model, loader(np.arange(len(data))))
            ordered = np.empty(len(data))
            ordered[ids] = values
            name = f'{name_prefix}_{seed}'
            if regression:
                predictions[name + '__prediction'] = ordered
            else:
                predictions[name + '__probability'] = ordered
                predictions[name + '__prediction'] = (ordered >= best[2]).astype(int)
                thresholds[name] = best[2]
            states[name] = dict(trainable_state=best[1], train_layers=layers, architecture=architecture,
                                stats_dim=stats.shape[1], target_mean=target_mean, target_scale=target_scale,
                                threshold=best[2])
            torch.save(states[name], output / f'{name}.pt')
            histories[name] = history
            run_records[name] = dict(seed=seed, train_layers=layers, best_epoch=best[3],
                                     epochs_run=len(history), wall_seconds=time.monotonic() - started,
                                     trainable_encoder_parameters=sum(p.numel() for p in encoder_parameters),
                                     head_parameters=sum(p.numel() for p in model.head.parameters()))
            model.to('cpu')
            if device.type == 'cuda':
                torch.cuda.empty_cache()
    (output / 'training_history.json').write_text(json.dumps(histories, indent=2))
    class_balance = ({split: dict(n=int((data.split == split).sum()),
                                  improved=int(y[data.split.eq(split).to_numpy()].sum()))
                      for split in ['train', 'validation'] if split in set(data.split)}
                     if not regression else None)
    write_run(output, predictions, config['task'],
              dict(config=config, thresholds=thresholds, runs=run_records, class_balance=class_balance,
                   tokenization=truncation, hardware=describe_device(device)),
              dict(transform=transform, states={n: {k: v for k, v in s.items() if k != 'trainable_state'}
                                                for n, s in states.items()}))


if __name__ == '__main__':
    # Preserve the standalone command published by the joint-target pilot.
    # Config-driven per-task experiments continue through models.train.
    from .finetune_joint import main
    main()
