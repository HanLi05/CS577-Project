"""Training-fitted numeric and text features shared by every linear experiment."""
from pathlib import Path
import json
import numpy as np
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from .dataset import sha256


def statistics_transformer(feature_set='current'):
    if feature_set not in {'current', 'history', 'current_history'}:
        raise ValueError(f'Unknown statistics feature set: {feature_set}')
    current = [
        ('scores', make_pipeline(SimpleImputer(strategy='median', add_indicator=True),
                                 StandardScaler()), ['current_relative', 'tournament_average']),
        ('round', OneHotEncoder(categories=[[0, 1, 2, 3]], sparse_output=False,
                               handle_unknown='ignore'), ['current_round']),
    ]
    history = [
        ('history_values', make_pipeline(
            SimpleImputer(strategy='median', keep_empty_features=True), StandardScaler()),
         ['history_mean_8', 'history_mean_50', 'history_std_50']),
        ('history_count', StandardScaler(), ['history_n_rounds']),
        ('history_missing', 'passthrough', ['history_missing', 'history_std_missing']),
    ]
    return ColumnTransformer((current if feature_set != 'history' else []) +
                             (history if feature_set != 'current' else []))


def text_variants(interviews, masks=None):
    """Joined answer-only and Q&A text; masks optionally keep a subset of usable segments."""
    answers, qa = [], []
    for row, segments in enumerate(interviews.segments):
        usable = [s for s in segments if s.get('answer', '').strip()]
        if not usable:
            raise ValueError('Interview has no player answers')
        if masks is not None:
            if len(masks[row]) != len(usable):
                raise ValueError('Segment mask does not match usable interview segments')
            usable = [s for s, kept in zip(usable, masks[row]) if kept]
        answers.append(' '.join(s['answer'] for s in usable))
        qa.append(' '.join((s.get('question', '') + ' ' + s['answer']).strip() for s in usable))
    return dict(answers=answers, qa=qa)


def split_model_name(name):
    """'combined_tfidf_qa@forward' -> ('combined_tfidf_qa', 'forward'); no suffix -> subset None."""
    base, marker, subset = name.partition('@')
    if marker and not subset:
        raise ValueError(f'Empty segment subset in model name: {name}')
    return base, subset or None


def load_embeddings(directory, representation, data, snapshot):
    path = Path(directory) / f'{representation}.npz'
    metadata = json.loads(path.with_suffix('.json').read_text())
    for name, digest in metadata['input_hashes'].items():
        if sha256(Path(snapshot) / name) != digest:
            raise ValueError(f'Embedding input changed: {name}; encode this snapshot again')
    with np.load(path, allow_pickle=False) as saved:
        ids = saved['ids'].tolist()
        if ids != data.interview_id.tolist():
            raise ValueError('Embedding interview order does not match the snapshot')
        result = {name: saved[name].copy() for name in ['vectors', 'offsets', 'mean_vectors']}
    if not np.isfinite(result['vectors']).all() or not np.all(np.diff(result['offsets']) > 0):
        raise ValueError('Invalid segment embeddings')
    return result, metadata


def build_features(data, text, train, model_names, embeddings, statistics_feature_set='current',
                   segment_masks=None):
    """Never fits on validation/test rows. No target columns enter feature selection.

    Names with '@subset' use only that subset of segments (see models/forward.py):
    TF-IDF on the retained text, MiniLM as the mean of retained cached segment vectors
    (embeddings['<representation>_segments']). Subset features gain a 'subset_empty'
    indicator so interviews without retained segments are explicit, never dropped.
    """
    from .forward import subset_means
    segment_masks = segment_masks or {}
    transforms, features = {}, {}
    required = set(model_names)
    required.update(name.removeprefix('combined_') for name in model_names if name.startswith('combined_'))
    if 'statistics' in required or any(n.startswith('combined_') for n in required):
        transform = statistics_transformer(statistics_feature_set).fit(data.loc[train])
        features['statistics'] = transform.transform(data)
        transforms['statistics'] = transform
    if 'round_only' in required:
        transform = OneHotEncoder(categories=[[0, 1, 2, 3]], sparse_output=False).fit(data.loc[train, ['current_round']])
        features['round_only'] = transform.transform(data[['current_round']])
        transforms['round_only'] = transform
    variants = {None: text_variants(text)}
    for name in sorted(required):
        base, subset = split_model_name(name)
        if subset is not None and subset not in segment_masks:
            raise ValueError(f'No segment masks supplied for subset {subset}')
        if subset is not None and subset not in variants:
            variants[subset] = text_variants(text, segment_masks[subset])
        empty = (None if subset is None else
                 np.array([not m.any() for m in segment_masks[subset]], dtype=float)[:, None])
        if base.startswith('tfidf_'):
            representation = base.removeprefix('tfidf_')
            values = np.array(variants[subset][representation])
            transform = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=15000,
                                        sublinear_tf=True, token_pattern=r'(?u)\b\w+\b')
            transform.fit(values[train])
            features[name] = transform.transform(values)
            if empty is not None:
                features[name] = sparse.hstack([features[name], sparse.csr_matrix(empty)], format='csr')
            transforms[name] = transform
        elif base.startswith('bert_'):
            representation = base.removeprefix('bert_').removesuffix('_scaled')
            values = (embeddings[representation] if subset is None else
                      subset_means(embeddings[representation + '_segments'], segment_masks[subset]))
            if base.endswith('_scaled'):
                transform = StandardScaler().fit(values[train])
                values = transform.transform(values)
                transforms[name] = transform
            features[name] = values if empty is None else np.column_stack([values, empty])
    for name in model_names:
        if name.startswith('combined_'):
            language = features[name.removeprefix('combined_')]
            stats = features['statistics']
            features[name] = (sparse.hstack([stats, language], format='csr')
                              if sparse.issparse(language) else np.column_stack([stats, language]))
    missing = set(model_names) - features.keys()
    if missing:
        raise ValueError(f'Unknown model feature configuration: {missing}')
    return {name: features[name] for name in model_names}, transforms
