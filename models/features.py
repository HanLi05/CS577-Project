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


def statistics_transformer():
    return ColumnTransformer([
        ('scores', make_pipeline(SimpleImputer(strategy='median', add_indicator=True),
                                 StandardScaler()), ['current_relative', 'tournament_average']),
        ('round', OneHotEncoder(categories=[[0, 1, 2, 3]], sparse_output=False,
                               handle_unknown='ignore'), ['current_round']),
    ])


def text_variants(interviews):
    answers, qa = [], []
    for segments in interviews.segments:
        usable = [s for s in segments if s.get('answer', '').strip()]
        if not usable:
            raise ValueError('Interview has no player answers')
        answers.append(' '.join(s['answer'] for s in usable))
        qa.append(' '.join((s.get('question', '') + ' ' + s['answer']).strip() for s in usable))
    return dict(answers=answers, qa=qa)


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


def build_features(data, text, train, model_names, embeddings):
    """Never fits on validation/test rows. No target columns enter feature selection."""
    transforms, features = {}, {}
    required = set(model_names)
    required.update(name.removeprefix('combined_') for name in model_names if name.startswith('combined_'))
    if 'statistics' in required or any(n.startswith('combined_') for n in required):
        transform = statistics_transformer().fit(data.loc[train])
        features['statistics'] = transform.transform(data)
        transforms['statistics'] = transform
    if 'round_only' in required:
        transform = OneHotEncoder(categories=[[0, 1, 2, 3]], sparse_output=False).fit(data.loc[train, ['current_round']])
        features['round_only'] = transform.transform(data[['current_round']])
        transforms['round_only'] = transform
    variants = text_variants(text)
    for name in sorted(required):
        if name.startswith('tfidf_'):
            representation = name.removeprefix('tfidf_')
            values = np.array(variants[representation])
            transform = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=15000,
                                        sublinear_tf=True, token_pattern=r'(?u)\b\w+\b')
            transform.fit(values[train])
            features[name] = transform.transform(values)
            transforms[name] = transform
        elif name.startswith('bert_'):
            representation = name.removeprefix('bert_').removesuffix('_scaled')
            values = embeddings[representation]
            if name.endswith('_scaled'):
                transform = StandardScaler().fit(values[train])
                values = transform.transform(values)
                transforms[name] = transform
            features[name] = values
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
