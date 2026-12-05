# Forward-looking interview segments

The proposal requires a third text representation: subsets of statements about
confidence, preparation, strategy, physical condition and expectations for
upcoming rounds. They are identified by rule-based filtering of questions and
responses, with a manual accuracy check on a sample. Experiment 6 compares full
interviews, forward-looking statements and non-forward-looking statements, and
removes individual categories to measure their contributions.

## Approach

Tag every usable segment (a non-empty answer with its question) using a versioned
regular-expression lexicon, `data/decisions/forward_lexicon_v1.json`. A segment
can match several categories. It is forward-looking if it matches any category.
Matching uses lowercased question and answer text with normalized apostrophes.
Tags never use scores, labels or splits.

Subsets are boolean masks over the usable segments of each interview, in the same
order as the frozen embedding caches:

| Subset | Segments kept |
|---|---|
| `forward` | Any category matched |
| `nonforward` | No category matched |
| `random_matched` | A seeded random sample with the same count as `forward`. This is a length control, so that "less text" is not mistaken for "different text" |
| `minus_<category>` | All segments except those matching that category |

Model names gain an `@subset` suffix, for example `tfidf_qa@forward` or
`combined_bert_answers@minus_physical_condition`. TF-IDF uses the joined
retained segments. MiniLM uses the mean of retained cached segment vectors, so no
re-encoding is needed and the frozen encoder is identical to the full model.
Empty subsets are kept as a zero language vector with an explicit `subset_empty`
indicator. They are never dropped, because dropping them would change the cohort.

The within-event-round shuffle and training-only shuffle permute interview text
and segment vectors together before tagging, so controls remain consistent.

## Manual validation

`python -m models.forward sample` exports a blind, stratified sample of
training-split segments: question and answer only, with empty category columns.
Predicted tags go to a separate key file. One annotator labels the sample before
opening the key. `python -m models.forward score` then reports precision, recall
and F1 per category and for "any forward". The lexicon is frozen as v1 before
any model comparison. If it is revised, the revision is a new file version, and
revisions are judged only against the annotation sample, never against model
metrics.

## Experiments

New recipes `forward_regression.json` and `forward_classification.json` fit
language-only and statistics+language Ridge/logistic models. They cover Q&A
TF-IDF and raw answer MiniLM for: full, `forward`, `nonforward`,
`random_matched`, and the five `minus_<category>` subsets. All use
current+history statistics, validation-only development, and the existing
tuning grids. Runs record lexicon hash, subset coverage and empty-subset counts.

## Out of scope (deadline)

Attention/MLP over subsets, lexicon learning, and per-category "only" subsets.
The neural mean-pool comparison may be added later by masking the segment
loader. It must then handle empty interviews explicitly.

## Validation

Tests cover lexicon matching, apostrophe and case normalization, mask
semantics, random-matched counts and determinism, alignment with cache segment
counts, empty-subset indicators, end-to-end linear runs with subset models, and
the blind sample/score round trip.
