"""One PyTorch training loop shared by regression and binary interview models."""
import random
import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import mean_absolute_error, roc_auc_score
from .attention import InterviewModel
from .features import statistics_transformer, load_embeddings
from .linear import choose_threshold
from .dataset import prepare_task_data as prepare_data
from .evaluate import write_run
from .device import resolve_device, describe_device


class Interviews(Dataset):
    """text_source[i] names the snapshot row whose segments row i reads (identity unless shuffled)."""
    def __init__(self, indices, vectors, offsets, stats, targets, text_source=None):
        self.indices, self.vectors, self.offsets = indices, vectors, offsets
        self.stats, self.targets = stats, targets
        self.text_source = text_source

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i = self.indices[index]
        t = i if self.text_source is None else self.text_source[i]
        return self.vectors[self.offsets[t]:self.offsets[t+1]], self.stats[i], self.targets[i], i


def collate(rows):
    length = max(len(r[0]) for r in rows)
    answers = torch.zeros(len(rows), length, 384)
    padding = torch.ones(len(rows), length, dtype=torch.bool)
    for i, (values, _, _, _) in enumerate(rows):
        answers[i, :len(values)] = torch.from_numpy(values)
        padding[i, :len(values)] = False
    return (answers, padding, torch.tensor(np.stack([r[1] for r in rows])),
            torch.tensor([r[2] for r in rows], dtype=torch.float32), np.array([r[3] for r in rows]))


def train_attention(config, output):
    from .screening import freeze_screening
    from .train import shuffle_settings, event_round_order
    config = freeze_screening(config)
    full, data, _, keep, y = prepare_data(config)
    cache, encoding = load_embeddings(config['embeddings'], config.get('representation', 'answers'),
                                     full, config['data'])
    # Preserve full-snapshot offsets, while selecting only eligible examples by index.
    selected = np.flatnonzero(keep)
    train_rows = data.split.eq('train').to_numpy()
    validation_rows = data.split.eq('validation').to_numpy()
    if config.get('statistics_feature_set', 'current') == 'none':
        # Language-only neural model (proposal: MLPs with *optional* statistical features).
        transform, numeric = None, np.zeros((len(data), 0), dtype=np.float32)
    else:
        transform = statistics_transformer(config.get('statistics_feature_set', 'current')).fit(
            data.loc[train_rows])
        numeric = transform.transform(data).astype(np.float32)
    stats = np.zeros((len(full), numeric.shape[1]), dtype=np.float32)
    stats[selected] = numeric
    regression = config['task'] == 'regression'
    target_mean = float(y[train_rows].mean()) if regression else 0.
    target_scale = float(y[train_rows].std()) if regression else 1.
    if target_scale <= 0:
        raise ValueError('Target training variance must be positive')
    targets = np.zeros(len(full), dtype=np.float32)
    targets[selected] = ((y - target_mean) / target_scale).astype(np.float32)
    train_ids, val_ids = selected[train_rows], selected[validation_rows]
    # Optional language controls remap which snapshot row supplies each example's segments.
    text_source = np.arange(len(full))
    scope, shuffle_seed = shuffle_settings(config)
    shuffle = None
    if scope == 'training':
        text_source[train_ids] = np.random.default_rng(shuffle_seed).permutation(train_ids)
        shuffle = dict(scope=scope, seed=shuffle_seed, rows=len(data), rows_reassigned=len(train_ids))
    elif scope == 'event_round':
        order, shuffle = event_round_order(data, shuffle_seed)
        text_source[selected] = selected[order]
    if shuffle:
        print(f'Language shuffle: {shuffle}', flush=True)
    torch.set_num_threads(config.get('threads', 4))
    device = resolve_device(config.get('device', 'auto'))
    print(f'Training on {device}', flush=True)
    training = config.get('training', {})
    architecture = config.get('architecture', {})
    batch_size = training.get('batch_size', 64)

    def loader(ids, shuffle=False, seed=42):
        return DataLoader(Interviews(ids, cache['vectors'], cache['offsets'], stats, targets, text_source),
                          batch_size=batch_size, shuffle=shuffle, collate_fn=collate, num_workers=0,
                          generator=torch.Generator().manual_seed(seed))

    def predict(model, batches):
        model.eval()
        ids, values = [], []
        with torch.inference_mode():
            for answers, padding, numeric, _, index in batches:
                prediction = model(answers.to(device), padding.to(device), numeric.to(device))
                prediction = prediction * target_scale + target_mean if regression else torch.sigmoid(prediction)
                ids.extend(index.tolist())
                values.extend(prediction.float().cpu().numpy().tolist())
        return np.array(ids), np.array(values)

    predictions = data[['interview_id', 'event_key', 'stage', 'split']].copy()
    predictions['label'] = y
    states, histories, thresholds, run_records = {}, {}, {}, {}
    for pooling in config.get('pooling', ['mean_pool', 'attention']):
        if pooling not in ['mean_pool', 'attention']:
            raise ValueError('pooling must be mean_pool or attention')
        for seed in config.get('seeds', [42, 43, 44]):
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if device.type == 'cuda':
                torch.cuda.manual_seed_all(seed)
            model = InterviewModel(stats.shape[1], attention=pooling == 'attention', **architecture).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=training.get('learning_rate', 3e-4),
                                          weight_decay=training.get('weight_decay', 1e-3))
            best, stale, history = None, 0, []
            for epoch in range(1, training.get('max_epochs', 30) + 1):
                model.train()
                total, count = 0., 0
                # A persistent generator gives a new shuffle each epoch, deterministically.
                if epoch == 1:
                    train_loader = loader(train_ids, True, seed)
                for answers, padding, numeric, target, _ in train_loader:
                    answers, padding = answers.to(device), padding.to(device)
                    numeric, target = numeric.to(device), target.to(device)
                    optimizer.zero_grad(set_to_none=True)
                    prediction = model(answers, padding, numeric)
                    loss = (torch.nn.functional.mse_loss(prediction, target) if regression else
                            torch.nn.functional.binary_cross_entropy_with_logits(prediction, target))
                    if not torch.isfinite(loss):
                        raise ValueError('Nonfinite training loss')
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    optimizer.step()
                    total += float(loss.detach()) * len(target)
                    count += len(target)
                ids, values = predict(model, loader(val_ids))
                actual = targets[ids] * target_scale + target_mean if regression else targets[ids]
                if regression:
                    score = float(mean_absolute_error(actual, values))
                    rank, threshold = (-score,), None
                    improved = best is None or score < -best[0][0] - 1e-4
                else:
                    score, threshold = choose_threshold(actual, values)
                    rank = (score, float(roc_auc_score(actual, values)))
                    improved = best is None or rank > best[0]
                history.append(dict(epoch=epoch, train_loss=total/count, validation_score=score,
                                    threshold=threshold))
                print(f'{pooling} seed={seed} epoch={epoch} validation={score:.4f}', flush=True)
                if improved:
                    # CPU copies keep checkpoints portable and free GPU memory.
                    best = (rank, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                            threshold, epoch)
                    stale = 0
                else:
                    stale += 1
                if stale >= training.get('patience', 5):
                    break
            model.load_state_dict(best[1])
            ids, values = predict(model, loader(selected))
            lookup = dict(zip(ids, values))
            ordered = np.array([lookup[i] for i in selected])
            name = f'{pooling}_{seed}'
            if regression:
                predictions[name + '__prediction'] = ordered
            else:
                predictions[name + '__probability'] = ordered
                predictions[name + '__prediction'] = (ordered >= best[2]).astype(int)
                thresholds[name] = best[2]
            states[name] = dict(state_dict=best[1], architecture=architecture, attention=pooling == 'attention',
                                stats_dim=stats.shape[1], target_mean=target_mean,
                                target_scale=target_scale, threshold=best[2])
            torch.save(states[name], output / f'{name}.pt')
            histories[name] = history
            run_records[name] = dict(seed=seed, best_epoch=best[3], parameters=sum(p.numel() for p in model.parameters()))
    (output / 'training_history.json').write_text(json.dumps(histories, indent=2))
    class_balance = ({split: dict(n=int((data.split == split).sum()),
                                  improved=int(y[data.split.eq(split).to_numpy()].sum()))
                      for split in ['train', 'validation'] if split in set(data.split)}
                     if not regression else None)
    write_run(output, predictions, config['task'],
              dict(config=config, thresholds=thresholds, encoding=encoding, runs=run_records,
                   class_balance=class_balance, language_shuffle=shuffle, hardware=describe_device(device)),
              dict(transform=transform, states=states))
