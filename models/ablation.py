"""Validation-only perturbations of trusted, locally saved interview models."""
from dataclasses import dataclass
from pathlib import Path
import json
import pickle

import numpy as np
import pandas as pd
import torch

from .attention import InterviewModel
from .dataset import prepare_task_data, sha256
from .features import load_embeddings
from .forward import usable_segments
from .training import collate


@dataclass
class AnalysisRun:
    config: dict
    data: pd.DataFrame
    text: pd.DataFrame
    vectors: list[np.ndarray]
    stats: np.ndarray
    models: dict[str, InterviewModel]
    states: dict[str, dict]
    saved: pd.DataFrame
    hashes: dict[str, str]


def load_run(run: Path, seeds: tuple[int, ...] = (42, 43, 44)) -> AnalysisRun:
    """Reuse saved preprocessing and checkpoints; never fit or infer on test rows."""
    run = Path(run)
    config = json.loads((run / 'config.json').read_text())
    metadata = json.loads((run / 'metadata.json').read_text())
    required = dict(kind='attention', task='regression', outcome='next', representation='answers',
                    statistics_feature_set='current_history', tournament_filter='all',
                    development_only=True)
    if any(config.get(k) != v for k, v in required.items()):
        raise ValueError(f'Analysis requires {required}')
    if config.get('shuffle_scope', 'none') != 'none' or config.get('shuffle_training_text', False):
        raise ValueError('Analysis requires an unshuffled run')
    if metadata.get('config') != config:
        raise ValueError('Saved config and metadata disagree')
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Checkpoint seeds must be nonempty and unique')
    snapshot, embedding_dir = Path(config['data']), Path(config['embeddings'])
    inputs = config.get('input_hashes', {})
    if not {'prediction_dataset.parquet', 'interviews.parquet', 'event_splits.csv'}.issubset(inputs):
        raise ValueError('Run is missing snapshot input hashes')
    for name, digest in inputs.items():
        if Path(name).name != name or sha256(snapshot / name) != digest:
            raise ValueError(f'Snapshot input hash changed: {name}')
    full, data, text, keep, _ = prepare_task_data(config)
    cache, _ = load_embeddings(embedding_dir, 'answers', full, snapshot)
    offsets, vectors = cache['offsets'], cache['vectors']
    if (len(offsets) != len(full) + 1 or offsets[0] != 0 or offsets[-1] != len(vectors)
            or not np.issubdtype(offsets.dtype, np.integer) or vectors.shape[1:] != (384,)):
        raise ValueError('Invalid segment cache dimensions or offsets')
    if not np.array_equal(np.diff(offsets)[keep], text.segments.map(lambda s: len(usable_segments(s)))):
        raise ValueError('Cached segment counts do not match the snapshot')
    validation = data.split.eq('validation').to_numpy()
    indices = np.flatnonzero(keep)[validation]
    data = data.loc[validation].reset_index(drop=True)
    text = text.loc[validation].reset_index(drop=True)
    segment_vectors = [vectors[offsets[i]:offsets[i+1]].copy() for i in indices]
    if any(len(usable_segments(s)) != len(v) for s, v in zip(text.segments, segment_vectors)):
        raise ValueError('Cached segment count does not match usable interview segments')
    saved = pd.read_csv(run / 'predictions.csv', dtype={'interview_id': str, 'event_key': str},
                        converters={'label': float})
    if saved.interview_id.duplicated().any() or not saved.split.isin(['train', 'validation']).all():
        raise ValueError('Saved prediction IDs or development splits are invalid')
    saved = saved.loc[saved.split.eq('validation')].reset_index(drop=True)
    for column in ['interview_id', 'event_key', 'stage', 'split']:
        if saved[column].tolist() != data[column].astype(str).tolist():
            raise ValueError(f'Saved validation {column} order differs from snapshot')
    if not np.array_equal(saved.label.to_numpy(), data.target.to_numpy()):
        raise ValueError('Saved validation labels differ from snapshot')
    # models.pkl is an existing trusted local training artifact, not an uploaded pickle.
    with (run / 'models.pkl').open('rb') as stream:
        fitted = pickle.load(stream)
    stats = fitted['transform'].transform(data).astype(np.float32)
    if not np.isfinite(stats).all():
        raise ValueError('Nonfinite transformed statistics')
    models, states = {}, {}
    paths = [run / name for name in ['config.json', 'metadata.json', 'predictions.csv', 'models.pkl']]
    paths += [snapshot / name for name in inputs]
    paths += [embedding_dir / 'answers.npz', embedding_dir / 'answers.json']
    for pooling in ['attention', 'mean_pool']:
        for seed in seeds:
            name = f'{pooling}_{seed}'
            path = run / f'{name}.pt'
            state = torch.load(path, map_location='cpu', weights_only=True)
            if (state['stats_dim'] != stats.shape[1] or state['attention'] != (pooling == 'attention')
                    or not np.isfinite([state['target_mean'], state['target_scale']]).all()
                    or state['target_scale'] <= 0):
                raise ValueError(f'Invalid checkpoint dimensions or normalization: {name}')
            model = InterviewModel(state['stats_dim'], attention=state['attention'], **state['architecture'])
            model.load_state_dict(state['state_dict'])
            if any(not torch.isfinite(p).all() for p in model.parameters()):
                raise ValueError(f'Nonfinite checkpoint parameters: {name}')
            if name + '__prediction' not in saved:
                raise ValueError(f'Missing saved predictions: {name}')
            models[name], states[name] = model.eval(), state
            paths.append(path)
    hashes = {str(path.resolve()): sha256(path) for path in paths}
    return AnalysisRun(config, data, text, segment_vectors, stats, models, states, saved, hashes)


def predict(run: AnalysisRun, model_name: str,
            removed: list[int | None]) -> tuple[np.ndarray, list[np.ndarray]]:
    """Return stroke predictions and final pooling weights in validation order."""
    if len(removed) != len(run.data) or any(index is not None for index in removed):
        raise ValueError('Full predictions require one None per interview')
    model, state = run.models[model_name], run.states[model_name]
    values, weights = [], []
    with torch.inference_mode():
        for start in range(0, len(run.data), 64):
            indices = range(start, min(start + 64, len(run.data)))
            answers, padding, numeric, _, _ = collate(
                [(run.vectors[i], run.stats[i], 0., i) for i in indices])
            predictions, attention = model(answers, padding, numeric, return_weights=True)
            predictions = predictions * state['target_scale'] + state['target_mean']
            if not torch.isfinite(predictions).all() or not torch.isfinite(attention).all():
                raise ValueError('Nonfinite model inference')
            values.extend(predictions.numpy().tolist())
            weights.extend(attention[j, :len(run.vectors[i])].numpy().copy() for j, i in enumerate(indices))
    return np.array(values), weights


def verify_full(run: AnalysisRun) -> pd.DataFrame:
    records = []
    for name in run.models:
        actual, _ = predict(run, name, [None] * len(run.data))
        expected = run.saved[name + '__prediction'].to_numpy()
        if not np.allclose(actual, expected, atol=1e-5, rtol=0):
            raise ValueError(f'Cannot reproduce saved predictions for {name}; max difference '
                             f'{np.max(np.abs(actual - expected))}')
        records.append(pd.DataFrame(dict(interview_id=run.data.interview_id, model=name,
                                         expected=expected, actual=actual,
                                         absolute_difference=np.abs(actual - expected))))
    return pd.concat(records, ignore_index=True)
