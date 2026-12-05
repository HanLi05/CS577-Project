"""Validation-only comparison of frozen and supervised MiniLM for both golf targets."""
import argparse
import copy
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from .dataset import prepare_task_data, sha256
from .evaluate import classification_metrics, regression_metrics
from .features import statistics_transformer, text_variants
from .linear import choose_threshold, fit_model, improvement_labels


def run(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    config = dict(data=str(args.data), task='regression', development_only=True,
                  tournament_filter=args.tournament_filter,
                  tournament_exclusions=args.tournament_exclusions)
    _, rows, interviews, _, target = prepare_task_data(config)
    assert set(rows.split) == {'train', 'validation'}
    train = rows.split.eq('train').to_numpy()
    validation = ~train
    post = rows.stage.eq('post').to_numpy(copy=True)
    labels = improvement_labels(rows.current_relative.to_numpy(), target)
    transformer = statistics_transformer('current_history').fit(rows.loc[train])
    numeric = transformer.transform(rows)
    mean, scale = target[train].mean(), target[train].std()
    scores = torch.as_tensor(numeric, dtype=torch.float32, device=device)
    y = torch.as_tensor((target - mean) / scale, dtype=torch.float32, device=device)
    binary = torch.as_tensor(labels, dtype=torch.float32, device=device)
    played = torch.as_tensor(post, device=device)

    tokenizer = AutoTokenizer.from_pretrained(args.encoder, local_files_only=True)
    encoder = AutoModel.from_pretrained(args.encoder, local_files_only=True).to(device)
    tokens = tokenizer(text_variants(interviews)['answers'], truncation=True,
                       max_length=args.tokens, padding='max_length', return_tensors='pt')
    encoder.requires_grad_(False).eval()

    def encode(ids):
        batch = {name: tensor[ids].to(device) for name, tensor in tokens.items()}
        hidden = encoder(**batch).last_hidden_state
        mask = batch['attention_mask'].unsqueeze(-1)
        return nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1), dim=1)

    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    (output / 'config.json').write_text(json.dumps(
        dict(config, **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
             snapshot_sha256=sha256(args.data / 'prediction_dataset.parquet')), indent=2))
    with torch.no_grad():
        vectors = torch.cat([encode(ids) for ids in np.array_split(
            np.arange(len(rows)), int(np.ceil(len(rows) / args.batch_size)))])
    print(f'Encoded {len(rows)} development interviews', flush=True)
    head = nn.Linear(vectors.shape[1] + scores.shape[1], 2).to(device)
    initial = copy.deepcopy(head.state_dict())
    train_ids = np.flatnonzero(train)
    val_ids = np.flatnonzero(validation)
    orders = [np.random.default_rng(args.seed + epoch).permutation(train_ids)
              for epoch in range(args.epochs)]
    results = {}
    predictions = rows.loc[validation, ['interview_id', 'event_key', 'stage', 'split']].copy()
    predictions['next_relative'] = target[validation]
    predictions['improved'] = np.where(post[validation], labels[validation], np.nan)

    def record(name, relative, probability):
        actual = labels[validation & post]
        probability = probability[post[validation]]
        _, threshold = choose_threshold(actual, probability)
        results[name] = dict(regression_metrics(target[validation], relative),
                             classification=classification_metrics(actual, probability, threshold))
        predictions[name + '_relative'] = relative
        predictions[name + '_probability'] = np.nan
        predictions.loc[predictions.stage.eq('post'), name + '_probability'] = probability

    reg, _, _ = fit_model('regression', numeric, target, train, validation, {})
    clf, _, _ = fit_model('classification', numeric[post], labels[post], train[post], validation[post], {})
    record('statistics', reg.predict(numeric[validation]), clf.predict_proba(numeric[validation])[:, 1])

    for name in ('frozen', 'fine_tuned'):
        tuning = name == 'fine_tuned'
        head.load_state_dict(initial)
        layer = encoder.encoder.layer[-1]
        layer.requires_grad_(tuning)
        before = layer.output.dense.weight.detach().clone()
        groups = [{'params': head.parameters(), 'lr': args.head_lr}]
        if tuning:
            groups.append({'params': layer.parameters(), 'lr': args.encoder_lr})
        optimizer = torch.optim.AdamW(groups)
        # Keep encoder dropout disabled in both arms so encoder adaptation is the comparison.
        for epoch, order in enumerate(orders, 1):
            for start in range(0, len(order), args.batch_size):
                ids = order[start:start + args.batch_size]
                optimizer.zero_grad()
                prediction = head(torch.cat([encode(ids) if tuning else vectors[ids], scores[ids]], dim=1))
                loss = nn.functional.mse_loss(prediction[:, 0], y[ids])
                mask = played[ids]
                if mask.any():
                    loss = loss + nn.functional.binary_cross_entropy_with_logits(prediction[mask, 1], binary[ids][mask])
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite training loss')
                loss.backward()
                optimizer.step()
            print(f'{name}: epoch {epoch}/{args.epochs}', flush=True)
        updated = not torch.equal(before, layer.output.dense.weight)
        if updated != tuning:
            raise RuntimeError(f'Unexpected encoder weight update in {name}')
        with torch.no_grad():
            val_vectors = (torch.cat([encode(val_ids[start:start + args.batch_size])
                           for start in range(0, len(val_ids), args.batch_size)])
                           if tuning else vectors[val_ids])
            prediction = head(torch.cat([val_vectors, scores[val_ids]], dim=1))
            record(name, prediction[:, 0].cpu().numpy() * scale + mean,
                   prediction[:, 1].sigmoid().cpu().numpy())
        torch.save(dict(head=head.state_dict(), final_layer=layer.state_dict() if tuning else None,
                        target_mean=float(mean), target_scale=float(scale)), output / f'{name}.pt')
    with (output / 'statistics_transformer.pkl').open('wb') as stream:
        pickle.dump(transformer, stream)
    predictions.to_csv(output / 'validation_predictions.csv', index=False)
    (output / 'metrics.json').write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'encoder', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--tournament-filter', choices=['all', 'screened'], default='all')
    parser.add_argument('--tournament-exclusions', default='data/decisions/pga_tournament_exclusions.csv')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--tokens', type=int, default=64)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--head-lr', type=float, default=.003)
    parser.add_argument('--encoder-lr', type=float, default=2e-5)
    args = parser.parse_args()
    if min(args.tokens, args.batch_size, args.epochs, args.threads) < 1:
        parser.error('tokens, batch size, epochs, and threads must be positive')
    run(args)


if __name__ == '__main__':
    main()
