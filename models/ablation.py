"""Validation-only perturbations of trusted, locally saved interview models."""
from dataclasses import dataclass
from pathlib import Path
import json
import pickle
import hashlib
from numbers import Integral
import argparse
import importlib.metadata
import subprocess

import numpy as np
import pandas as pd
import torch

from .attention import InterviewModel
from .dataset import prepare_task_data, sha256
from .features import load_embeddings
from .forward import usable_segments, load_lexicon, tag_segment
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
    if len(removed) != len(run.data):
        raise ValueError('Supply one removed segment index per interview')
    return _predict_requests(run, model_name, list(enumerate(removed)))


def _predict_requests(run, model_name, requests):
    """Batch arbitrary (interview position, removed segment) requests by length."""
    for i, removed in requests:
        if not 0 <= i < len(run.data):
            raise ValueError('Invalid interview index')
        if removed is not None and (not isinstance(removed, Integral) or len(run.vectors[i]) < 2
                                    or not 0 <= removed < len(run.vectors[i])):
            raise ValueError('Invalid removed segment or all-masked interview')
    model, state = run.models[model_name], run.states[model_name]
    values, weights = np.empty(len(requests)), [None] * len(requests)
    order = sorted(range(len(requests)), key=lambda k: len(run.vectors[requests[k][0]]))
    with torch.inference_mode():
        for start in range(0, len(order), 64):
            batch = order[start:start+64]
            answers, padding, numeric, _, _ = collate(
                [(run.vectors[requests[k][0]], run.stats[requests[k][0]], 0., k) for k in batch])
            for j, k in enumerate(batch):
                removed = requests[k][1]
                if removed is not None:
                    padding[j, removed] = True
            predictions, attention = model(answers, padding, numeric, return_weights=True)
            predictions = predictions * state['target_scale'] + state['target_mean']
            if not torch.isfinite(predictions).all() or not torch.isfinite(attention).all():
                raise ValueError('Nonfinite model inference')
            for j, k in enumerate(batch):
                values[k] = predictions[j].item()
                weights[k] = attention[j, :len(run.vectors[requests[k][0]])].numpy().copy()
    return values, weights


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


def deletion_choices(weights: np.ndarray, word_counts: np.ndarray, interview_id: str,
                     draws: int = 20, seed: int = 42) -> pd.DataFrame:
    """Deterministic one-segment interventions, chosen without targets."""
    if (len(weights) == 0 or len(weights) != len(word_counts) or not np.isfinite(weights).all()
            or not np.isfinite(word_counts).all() or np.any(word_counts < 0) or draws < 1):
        raise ValueError('Invalid weights, word counts or draw count')
    n, top, bottom = len(weights), int(np.argmax(weights)), int(np.argmin(weights))
    bins = np.floor(np.log2(np.maximum(1, word_counts))).astype(int)
    candidates = np.flatnonzero(bins == bins[top])
    eligible, informative = n > 1, len(candidates) > 1
    rows = [dict(condition='full', draw=-1, removed_index=None),
            dict(condition='top', draw=-1, removed_index=top if eligible else None),
            dict(condition='bottom', draw=-1, removed_index=bottom if eligible else None)]
    for draw in range(draws):
        digest = hashlib.sha256(json.dumps([seed, str(interview_id), draw]).encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:16], 'big'))
        random_index, length_index = int(rng.integers(n)), int(rng.choice(candidates))
        rows += [dict(condition='random', draw=draw, removed_index=random_index if eligible else None),
                 dict(condition='random_length', draw=draw, removed_index=length_index if eligible else None)]
    frame = pd.DataFrame(rows)
    frame['removed_index'] = frame.removed_index.astype('Int64')
    frame['eligible'], frame['length_informative'] = eligible, informative
    return frame


def run_ablation(run: AnalysisRun, lexicon_path: Path, draws: int = 20,
                 seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    lexicon = load_lexicon(lexicon_path)
    segments = [usable_segments(s) for s in run.text.segments]
    word_counts = [np.array([len(s['answer'].split()) for s in row]) for row in segments]
    tags = [[sorted(tag_segment(s.get('question', ''), s['answer'], lexicon)) for s in row]
            for row in segments]
    segment_records, prediction_records = [], []
    seeds = [int(name.removeprefix('attention_')) for name in run.models if name.startswith('attention_')]
    for checkpoint_seed in seeds:
        attention_name = f'attention_{checkpoint_seed}'
        full_attention, weights = predict(run, attention_name, [None] * len(run.data))
        choices = [deletion_choices(w, counts, iid, draws, seed) for w, counts, iid in
                   zip(weights, word_counts, run.data.interview_id)]
        for i, row in enumerate(run.data.itertuples()):
            for j, segment in enumerate(segments[i]):
                segment_records.append(dict(interview_id=row.interview_id, event_key=row.event_key,
                    stage=row.stage, seed=checkpoint_seed, segment_index=j,
                    question=segment.get('question', ''), answer=segment['answer'],
                    word_count=int(word_counts[i][j]), categories=json.dumps(tags[i][j]),
                    weight=float(weights[i][j])))
        # One inference per distinct deletion; random draws still have separate records.
        requests = [(i, int(j)) for i, choice in enumerate(choices)
                    for j in sorted(choice.removed_index.dropna().unique())]
        for pooling in ['attention', 'mean_pool']:
            name = f'{pooling}_{checkpoint_seed}'
            full = full_attention if pooling == 'attention' else predict(run, name, [None] * len(run.data))[0]
            altered, _ = _predict_requests(run, name, requests)
            lookup = dict(zip(requests, altered))
            for i, row in enumerate(run.data.itertuples()):
                for choice in choices[i].itertuples():
                    removed = None if pd.isna(choice.removed_index) else int(choice.removed_index)
                    prediction_records.append(dict(interview_id=row.interview_id, event_key=row.event_key,
                        stage=row.stage, split='validation', seed=checkpoint_seed, model=pooling,
                        condition=choice.condition, draw=choice.draw, removed_index=removed,
                        removed_word_count=0 if removed is None else int(word_counts[i][removed]),
                        eligible=bool(choice.eligible), length_informative=bool(choice.length_informative),
                        label=float(row.target), prediction=float(full[i] if removed is None else lookup[i, removed])))
            print(f'{name}: {len(requests)} unique deletions, {len(run.data)} interviews', flush=True)
    predictions = pd.DataFrame(prediction_records)
    predictions['removed_index'] = predictions.removed_index.astype('Int64')
    return pd.DataFrame(segment_records), predictions


def _case_deletions(run, cases, segments, effects):
    selected = set(cases.interview_id)
    requests = [(i, j) for i, iid in enumerate(run.data.interview_id) if iid in selected
                for j in range(len(run.vectors[i])) if len(run.vectors[i]) > 1]
    full = effects[effects.condition.eq('full')].set_index(['interview_id', 'seed', 'model'])
    weights = segments.set_index(['interview_id', 'seed', 'segment_index']).weight
    records = []
    for name in run.models:
        model, seed = name.rsplit('_', 1)
        seed = int(seed)
        values, _ = _predict_requests(run, name, requests)
        for (i, removed), value in zip(requests, values):
            row = run.data.iloc[i]
            baseline = float(full.loc[(row.interview_id, seed, model), 'prediction'])
            records.append(dict(interview_id=row.interview_id, event_key=row.event_key, stage=row.stage,
                seed=seed, model=model, removed_index=removed,
                weight=float(weights.loc[row.interview_id, seed, removed]), label=float(row.target),
                full_prediction=baseline, prediction=float(value), signed_change=float(value-baseline),
                absolute_change=float(abs(value-baseline)),
                error_change=float(abs(row.target-value)-abs(row.target-baseline))))
    return pd.DataFrame(records, columns=['interview_id', 'event_key', 'stage', 'seed', 'model',
        'removed_index', 'weight', 'label', 'full_prediction', 'prediction', 'signed_change',
        'absolute_change', 'error_change'])


def main() -> None:
    from .ablation_report import effect_rows, summarize, select_cases, write_report
    from .forward import DEFAULT_LEXICON
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True, help='Trusted local regression run directory')
    parser.add_argument('--output', type=Path, required=True, help='Fresh analysis directory')
    parser.add_argument('--lexicon', type=Path, default=Path(DEFAULT_LEXICON))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Use a fresh analysis directory; existing outputs are never overwritten')
    torch.set_num_threads(4)
    run = load_run(args.run)
    lexicon = load_lexicon(args.lexicon)
    run.hashes[str(args.lexicon.resolve())] = lexicon['sha256']
    verification = verify_full(run)
    print(f'Verified {len(run.models)} models on {len(run.data)} validation interviews; '
          f'max difference {verification.absolute_difference.max():.3g}', flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    segments, predictions = run_ablation(run, args.lexicon)
    effects = effect_rows(predictions)
    summary = summarize(effects)
    cases = select_cases(effects)
    case_deletions = _case_deletions(run, cases, segments, effects)
    for name, frame in dict(verification=verification, segments=segments, predictions=predictions,
                            effects=effects, cases=cases, case_deletions=case_deletions).items():
        frame.to_csv(args.output / f'{name}.csv', index=False)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    write_report(args.output, segments, effects, summary, cases, case_deletions)
    for path, digest in run.hashes.items():
        if sha256(Path(path)) != digest:
            raise ValueError(f'Source artifact changed during analysis: {path}')
    repo = Path(__file__).resolve().parents[1]
    revision = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    manifest = dict(source_run=str(args.run.resolve()), git_revision=revision,
        code_hashes={str(path.relative_to(repo)): sha256(path) for path in sorted((repo / 'models').glob('*.py'))},
        settings=dict(seeds=[42, 43, 44], random_draws=20, random_seed=42,
                      bootstrap_draws=2000, bootstrap_seed=42, split='validation', device='cpu',
                      deletion='mask original segment position', length_bin='floor(log2(max(1, whitespace_words)))',
                      length_cohort='informative for every checkpoint seed'),
        input_hashes=run.hashes, lexicon=dict(version=lexicon['version'], sha256=lexicon['sha256']),
        versions={name: importlib.metadata.version(name) for name in ['numpy', 'pandas', 'torch', 'scikit-learn']},
        max_reproduction_error=float(verification.absolute_difference.max()),
        coverage=summary['coverage'], case_shortages=cases.attrs['shortages'],
        output_hashes={path.name: sha256(path) for path in sorted(args.output.iterdir()) if path.is_file()})
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    print(f'Analysis complete: {args.output}; coverage: {summary["coverage"]}', flush=True)


if __name__ == '__main__':
    main()
