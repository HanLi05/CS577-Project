"""Generate a blind timing/parser review worksheet without changing any labels."""
from pathlib import Path
import argparse
import json
import re
import numpy as np
import pandas as pd
from .dataset import load_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--per-year', type=int, default=10)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise ValueError('Use a new audit directory')
    data, text = load_snapshot(args.data)
    output.mkdir(parents=True)
    text = text.set_index('interview_id')
    sampled = pd.concat([group.sample(min(args.per_year, len(group)), random_state=42)
                         for _, group in data.groupby('year')])
    worksheet, pages = [], ['# Blind timing and parser review', '',
        'Verify identity, speaker extraction, stage and completed round independently. '
        'Automatic round labels and future outcomes are intentionally omitted.', '']
    for row in sampled.itertuples():
        interview = text.loc[row.interview_id]
        worksheet.append(dict(interview_id=row.interview_id, year=row.year, player=interview.player_name,
                              event=row.event_key, date=interview.interview_date, url=interview.transcript_url,
                              identity_correct='', parser_correct='', verified_stage='',
                              verified_completed_round='', evidence='', reviewer=''))
        pages += [f'## {row.interview_id}: {interview.player_name}',
                  f'{row.event_key}; {interview.interview_date}', interview.transcript_url, '']
        for segment in interview.segments:
            pages += ['Q: ' + segment.get('question', ''), 'A: ' + segment['answer'], '']
    pd.DataFrame(worksheet).to_csv(output / 'manual_review.csv', index=False)
    (output / 'interviews.md').write_text('\n'.join(pages))
    methods = text.loc[data.interview_id].matching_method.value_counts().to_dict() if 'matching_method' in text else {}
    flags = []
    pattern = re.compile(r'\b(?:round of|shot|shooting|carded|posted|signed for)\s+(?:an?\s+)?(6\d|7\d|8\d)\b', re.I)
    scores_path = Path(args.data) / 'scores.parquet'
    if scores_path.exists():
        scores = pd.read_parquet(scores_path)
        scores['round'] = scores['round'].astype(int)
        score_index = scores.set_index(['event_key', 'event_id', 'player_id', 'round'])
        for row in data[data.stage == 'post'].itertuples():
            interview = text.loc[row.interview_id]
            excerpt = ' '.join(s.get('question', '') + ' ' + s['answer'] for s in interview.segments[:3])
            matches = list(pattern.finditer(excerpt))
            mentioned = sorted({int(m.group(1)) for m in matches})
            actual = score_index.loc[(row.event_key, row.event_id, row.player_id, row.current_round), 'strokes']
            if mentioned and actual not in mentioned:
                flags.append(dict(interview_id=row.interview_id, assigned_strokes=float(actual),
                                  mentioned_scores=str(mentioned), snippet=excerpt[:1200], url=interview.transcript_url))
    pd.DataFrame(flags, columns=['interview_id', 'assigned_strokes', 'mentioned_scores', 'snippet', 'url']).to_csv(output / 'score_flags.csv', index=False)
    summary = dict(examples=len(data), matching_methods=methods, manual_review_examples=len(worksheet),
                   score_flags=len(flags), warning='Heuristic flags are not confirmed errors; review past-round, hypothetical and other-player references. No labels are changed.')
    (output / 'diagnostics.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
