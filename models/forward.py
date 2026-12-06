"""Rule-based forward-looking segment tags, subset masks, and the blind manual check.

Segments are the usable (non-empty answer) question/answer pairs of an interview, in
the same order as the frozen embedding caches. Tags never use labels, scores or splits.
"""
from pathlib import Path
import argparse
import hashlib
import json
import re
import numpy as np
import pandas as pd

DEFAULT_LEXICON = 'data/decisions/forward_lexicon_v1.json'
CATEGORIES = ('confidence', 'physical_condition', 'preparation', 'strategy', 'upcoming_rounds')
BASE_SUBSETS = ('forward', 'nonforward', 'random_matched')
APOSTROPHES = str.maketrans({'’': "'", '‘': "'", '`': "'"})


def subset_names():
    return list(BASE_SUBSETS) + [f'minus_{category}' for category in CATEGORIES]


def load_lexicon(path=DEFAULT_LEXICON):
    path = Path(path)
    raw = path.read_bytes()
    lexicon = json.loads(raw)
    categories = lexicon.get('categories', {})
    if tuple(categories) != CATEGORIES:
        raise ValueError(f'Lexicon categories must be exactly {CATEGORIES}, in order')
    compiled = {}
    for category, patterns in categories.items():
        if not patterns:
            raise ValueError(f'Lexicon category {category} has no patterns')
        compiled[category] = re.compile('|'.join(f'(?:{p})' for p in patterns), re.IGNORECASE)
    return dict(version=lexicon.get('version', path.stem), sha256=hashlib.sha256(raw).hexdigest(),
                path=str(path), patterns=compiled)


def normalize(text):
    return ' '.join((text or '').translate(APOSTROPHES).lower().split())


def tag_segment(question, answer, lexicon):
    """Categories matched anywhere in the question or the answer."""
    text = normalize(question) + ' \n ' + normalize(answer)
    return frozenset(c for c, pattern in lexicon['patterns'].items() if pattern.search(text))


def usable_segments(segments):
    """Exactly the segments the encoder and text_variants use, in the same order."""
    return [s for s in segments if s.get('answer', '').strip()]


def tag_interviews(interviews, lexicon):
    """One list of category sets per interview row."""
    return [[tag_segment(s.get('question', ''), s['answer'], lexicon) for s in usable_segments(segments)]
            for segments in interviews.segments]


def subset_masks(tags, subset, seed=42):
    """Boolean mask per interview over its usable segments."""
    if subset == 'forward':
        return [np.array([bool(t) for t in row], dtype=bool) for row in tags]
    if subset == 'nonforward':
        return [np.array([not t for t in row], dtype=bool) for row in tags]
    if subset == 'random_matched':
        rng = np.random.default_rng(seed)
        masks = []
        for row in tags:
            count = sum(bool(t) for t in row)
            mask = np.zeros(len(row), dtype=bool)
            mask[rng.choice(len(row), size=count, replace=False)] = True
            masks.append(mask)
        return masks
    if subset.startswith('minus_') and subset.removeprefix('minus_') in CATEGORIES:
        category = subset.removeprefix('minus_')
        return [np.array([category not in t for t in row], dtype=bool) for row in tags]
    raise ValueError(f'Unknown segment subset: {subset}; choose from {subset_names()}')


def subset_means(segment_vectors, masks):
    """Mean of retained cached segment vectors; empty subsets become zero vectors."""
    rows = []
    for vectors, mask in zip(segment_vectors, masks):
        if len(vectors) != len(mask):
            raise ValueError('Cached segment count does not match usable interview segments')
        rows.append(vectors[mask].mean(axis=0) if mask.any() else np.zeros(vectors.shape[1], vectors.dtype))
    return np.stack(rows)


def segment_vector_rows(cache, keep):
    """Object array of per-interview (segments, 384) arrays for the selected snapshot rows."""
    offsets = cache['offsets']
    rows = np.flatnonzero(keep)
    result = np.empty(len(rows), dtype=object)
    for position, i in enumerate(rows):
        result[position] = cache['vectors'][offsets[i]:offsets[i+1]]
    return result


def coverage(tags, masks_by_subset, train=None):
    """Audit counts for run metadata; computed over the rows supplied (no labels)."""
    rows = range(len(tags)) if train is None else np.flatnonzero(train)
    segments = sum(len(tags[i]) for i in rows)
    summary = dict(interviews=len(rows), segments=segments,
                   category_segments={c: sum(c in t for i in rows for t in tags[i]) for c in CATEGORIES})
    summary['subsets'] = {name: dict(segments_kept=int(sum(masks[i].sum() for i in rows)),
                                     empty_interviews=int(sum(not masks[i].any() for i in rows)))
                          for name, masks in masks_by_subset.items()}
    return summary


# ---------------------------------------------------------------------------
# Blind manual validation (proposal: manually evaluate a sample of extractions)

def export_sample(snapshot, output, lexicon_path=DEFAULT_LEXICON, per_stratum=20, seed=42):
    """Training-split segments only, stratified by predicted primary tag; tags go to a separate key."""
    from .dataset import load_snapshot
    lexicon = load_lexicon(lexicon_path)
    data, text = load_snapshot(snapshot)
    train = data.split.eq('train').to_numpy()
    records = []
    for row, (interview_id, segments) in enumerate(zip(text.interview_id, text.segments)):
        if not train[row]:
            continue
        for index, segment in enumerate(usable_segments(segments)):
            tags = tag_segment(segment.get('question', ''), segment['answer'], lexicon)
            records.append(dict(interview_id=interview_id, segment_index=index,
                                question=segment.get('question', '').strip(),
                                answer=segment['answer'].strip(), tags=tags))
    rng = np.random.default_rng(seed)
    chosen = []
    for stratum in list(CATEGORIES) + ['none']:
        pool = [r for r in records if (stratum in r['tags'] if stratum != 'none' else not r['tags'])]
        taken = {(r['interview_id'], r['segment_index']) for r in chosen}
        pool = [r for r in pool if (r['interview_id'], r['segment_index']) not in taken]
        picks = rng.choice(len(pool), size=min(per_stratum, len(pool)), replace=False) if pool else []
        chosen.extend(pool[i] for i in picks)
    order = rng.permutation(len(chosen))
    chosen = [chosen[i] for i in order]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    blind = pd.DataFrame([dict(sample_id=f's{i:04d}', interview_id=r['interview_id'],
                               segment_index=r['segment_index'], question=r['question'], answer=r['answer'],
                               **{c: '' for c in CATEGORIES}, notes='')
                          for i, r in enumerate(chosen)])
    key = pd.DataFrame([dict(sample_id=f's{i:04d}', **{c: int(c in r['tags']) for c in CATEGORIES})
                        for i, r in enumerate(chosen)])
    blind.to_csv(output / 'annotate_me.csv', index=False)
    key.to_csv(output / 'predicted_key.csv', index=False)
    (output / 'sample.json').write_text(json.dumps(dict(
        snapshot=str(snapshot), lexicon=lexicon['version'], lexicon_sha256=lexicon['sha256'],
        seed=seed, per_stratum=per_stratum, segments=len(chosen), split='train',
        instructions='Fill each category column with 1 or 0 from the question and answer alone. '
                     'Do not open predicted_key.csv until every row is annotated.'), indent=2))
    return output


def score_sample(annotations, key):
    """Precision/recall/F1 of lexicon tags against manual labels, per category and for any-forward."""
    manual = pd.read_csv(annotations, dtype={'sample_id': str})
    predicted = pd.read_csv(key, dtype={'sample_id': str})
    merged = manual.merge(predicted, on='sample_id', suffixes=('_manual', '_predicted'), validate='one_to_one')
    if len(merged) != len(predicted):
        raise ValueError('Annotation and key sample IDs differ')
    columns = {}
    for c in CATEGORIES:
        values = pd.to_numeric(merged[f'{c}_manual'], errors='coerce')
        if values.isna().any() or not values.isin([0, 1]).all():
            raise ValueError(f'Every annotation in {c} must be 0 or 1')
        columns[c] = (values.astype(int).to_numpy().astype(bool),
                      merged[f'{c}_predicted'].astype(int).to_numpy().astype(bool))
    columns['any_forward'] = tuple(np.column_stack([columns[c][k] for c in CATEGORIES]).max(axis=1)
                                   for k in (0, 1))
    result = {}
    for name, (truth, guess) in columns.items():
        tp, fp, fn = int((truth & guess).sum()), int((~truth & guess).sum()), int((truth & ~guess).sum())
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / (tp + fn) if tp + fn else None
        f1 = (2 * precision * recall / (precision + recall)
              if precision is not None and recall is not None and precision + recall else None)
        result[name] = dict(support=int(truth.sum()), predicted=int(guess.sum()), true_positive=tp,
                            precision=precision, recall=recall, F1=f1)
    return dict(segments=len(merged), metrics=result)


KEYS = {'c': 'confidence', 'p': 'physical_condition', 'r': 'preparation', 's': 'strategy', 'u': 'upcoming_rounds'}
GUIDE = """Label what the PLAYER means about THEMSELVES (not keywords; other players or past years = 0):
  c  confidence          belief, comfort, trust, nerves, pressure, mental state
  p  physical_condition  injury, pain, fatigue, illness, energy, sleep/rest, their body
  r  preparation         practice, coaching, swing work, getting ready (incl. past prep for this event)
  s  strategy            game plan, aggressive vs. conservative, course management, club/target choice
  u  upcoming_rounds     expectations/goals/plans for the REST OF THIS TOURNAMENT
Type the letters that apply (e.g. "cu"), "-" or "0" for none, "b" back, "q" save and quit.
Add a note after "#", e.g. "u # ambiguous: talks about next week"."""


def parse_labels(reply):
    """'cu # note' -> ({category: 0/1}, note); '-' or '0' -> all zero; raises on unknown letters."""
    labels, _, note = reply.partition('#')
    labels = labels.strip().lower().replace(' ', '').replace(',', '')
    if labels in ('-', '0', 'none'):
        labels = ''
    unknown = set(labels) - set(KEYS)
    if unknown:
        raise ValueError(f"Unknown letters: {''.join(sorted(unknown))}")
    return {category: int(key in labels) for key, category in KEYS.items()}, note.strip()


def annotate(sample_dir, ask=input, show=print, width=100):
    """Interactive blind labelling of annotate_me.csv. Saves after every row; never reads the key."""
    import textwrap
    path = Path(sample_dir) / 'annotate_me.csv'
    frame = pd.read_csv(path, dtype={'sample_id': str}, keep_default_na=False)
    for category in CATEGORIES:
        frame[category] = frame[category].astype(str)
    frame['notes'] = frame['notes'].astype(str)
    done = lambda i: all(frame.at[i, c] in ('0', '1') for c in CATEGORIES)
    show(GUIDE)
    position = next((i for i in range(len(frame)) if not done(i)), len(frame))
    while position < len(frame):
        row = frame.iloc[position]
        show('\n' + '=' * width)
        show(f"[{position + 1}/{len(frame)}]  {sum(done(i) for i in range(len(frame)))} labelled")
        show('Q: ' + textwrap.fill(row.question or '(no question)', width, subsequent_indent='   '))
        show('A: ' + textwrap.fill(row.answer, width, subsequent_indent='   '))
        if done(position):
            show('Current: ' + (''.join(k for k, c in KEYS.items() if frame.at[position, c] == '1') or '-'))
        reply = ask('labels> ').strip()
        if reply.lower() == 'q':
            break
        if reply.lower() == 'b':
            position = max(0, position - 1)
            continue
        try:
            labels, note = parse_labels(reply)
        except ValueError as error:
            show(f'  {error}. {GUIDE.splitlines()[-2]}')
            continue
        for category, value in labels.items():
            frame.at[position, category] = str(value)
        if note:
            frame.at[position, 'notes'] = note
        frame.to_csv(path, index=False)
        position += 1
    remaining = sum(not done(i) for i in range(len(frame)))
    show(f'\nSaved {path}. {len(frame) - remaining}/{len(frame)} labelled.'
         + (' Run: python -m models.forward score ' + str(sample_dir) if not remaining else ' Run annotate again to resume.'))
    return remaining


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    sample = commands.add_parser('sample', help='Export a blind stratified training-split sample')
    sample.add_argument('--data', required=True)
    sample.add_argument('--output', required=True)
    sample.add_argument('--lexicon', default=DEFAULT_LEXICON)
    sample.add_argument('--per-stratum', type=int, default=20)
    sample.add_argument('--seed', type=int, default=42)
    score = commands.add_parser('score', help='Score completed annotations against the hidden key')
    score.add_argument('sample_dir')
    score.add_argument('--annotations', help='Default: SAMPLE_DIR/annotate_me.csv')
    label = commands.add_parser('annotate', help='Interactively label the blind sample (resumable)')
    label.add_argument('sample_dir')
    summary = commands.add_parser('summary', help='Tag coverage over training and validation interviews')
    summary.add_argument('--data', required=True)
    summary.add_argument('--lexicon', default=DEFAULT_LEXICON)
    args = parser.parse_args()
    if args.command == 'sample':
        path = export_sample(args.data, args.output, args.lexicon, args.per_stratum, args.seed)
        print(f'Annotate {path / "annotate_me.csv"}; keep predicted_key.csv closed until finished.')
    elif args.command == 'annotate':
        annotate(args.sample_dir)
    elif args.command == 'score':
        directory = Path(args.sample_dir)
        result = score_sample(args.annotations or directory / 'annotate_me.csv', directory / 'predicted_key.csv')
        (directory / 'scores.json').write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
    else:
        from .dataset import load_snapshot
        lexicon = load_lexicon(args.lexicon)
        data, text = load_snapshot(args.data)
        development = data.split.isin(['train', 'validation']).to_numpy()
        tags = tag_interviews(text.loc[development].reset_index(drop=True), lexicon)
        masks = {name: subset_masks(tags, name) for name in subset_names()}
        print(json.dumps(dict(lexicon=lexicon['version'], **coverage(tags, masks)), indent=2))


if __name__ == '__main__':
    main()
