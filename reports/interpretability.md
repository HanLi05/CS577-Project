# Interpretability and error analysis (proposal: qualitative analysis and attention weights)

Completed 2026-12-05 on the [rebuilt 2015–2025 artifacts](rebuild_2026_12_05.md).
All analyses use **validation rows only**, through `python -m models.interpret`,
which refuses non-development runs. Forward-looking categories use
`forward_lexicon_v1`, frozen unchanged after the blind sample check in
[forward_looking.md](forward_looking.md#tagger-accuracy) (any-forward precision
0.84, recall 0.92), so the attention-by-category table below stands.

## Learned attention is nearly uniform

The [tuned attention models](mlp_tuning.md) (current+history statistics, answers,
three seeds) were applied to every validation interview. Relative weight is a
segment's attention × the interview's segment count, so 1.0 equals mean pooling.

| Segments | Regression: relative weight (SD across seeds) | Classification |
|---|---:|---:|
| All | 1.000 | 1.000 |
| Forward-looking (any category) | 0.988 (0.012) | 0.980 (0.037) |
| Not forward-looking | 1.016 (0.016) | 1.026 (0.048) |
| Confidence | 0.981 (0.021) | 0.985 (0.054) |
| Physical condition | 0.982 (0.015) | 1.033 (0.012) |
| Preparation | 0.984 (0.013) | 1.001 (0.039) |
| Strategy | 0.980 (0.028) | 0.936 (0.083) |
| Upcoming rounds | 0.986 (0.012) | 0.969 (0.038) |

| Concentration | Regression | Classification |
|---|---:|---:|
| Median normalized attention entropy (1 = uniform) | 0.998 | 0.993 |
| Median largest relative weight per interview | 1.14 | 1.26 |
| First / middle / last answer (interviews with ≥3 answers) | 0.94 / 1.00 / 1.02 | 0.95 / 1.00 / 1.06 |

Attention barely departs from uniform. It does **not** favor forward-looking
statements; if anything they receive 1–2% *less* weight than other answers, within
about one seed SD. The first answer, which usually recaps the completed round,
gets about 5% less weight. Because the weights are nearly uniform, the attention
model behaves almost like mean pooling, consistent with neither pooling method
being consistently better (experiment 4).

## Errors by situation (regression, statistics + Q&A TF-IDF Ridge)

| Group | n | MAE | Mean residual |
|---|---:|---:|---:|
| Pre-tournament | 171 | 2.203 | +0.058 |
| Post-round | 824 | 2.060 | −0.103 |
| No prior history | 15 | 2.586 | −1.471 |
| 1–49 prior rounds | 80 | 2.449 | −0.275 |
| 50–199 prior rounds | 306 | 2.117 | −0.052 |
| 200+ prior rounds | 594 | 2.005 | −0.026 |
| Completed round ≤ −4 strokes vs. field | 383 | 2.101 | −0.141 |
| Completed round −4 to −1 | 323 | 1.980 | −0.124 |
| Completed round −1 to +1 | 88 | 2.165 | +0.100 |

Errors are largest before the tournament and for players with little scoring
history, which are exactly the cases where the statistics carry least
information. Negative mean residuals for strong completed rounds show that the
model still slightly over-predicts next-round quality for players coming off
good rounds. Most interviewed players fall in this group.

## What the text models use

Top Q&A TF-IDF coefficients (language-only models; full lists in `outputs/interpret/coef_*`):

| Model | Pushes toward | Example terms |
|---|---|---|
| Regression | Worse next round | "the cut", "amateur", "make the", "nervous", "nerves", "first tee", "caddie", "kids", "brother" |
| Regression | Better next round | "last week", "majors", "rory", "scottie", "win", "the fans", "your thoughts" |
| Classification | Improvement | "didn't", "frustrating", "unfortunately", "couldn't", "double", "wrong", "not" |
| Classification | No improvement | "great", "6 under", "66", "nice", "keep", "under", "i knew" |

The regression terms act as a **player-quality proxy**. Cut-line, amateur and
nerves vocabulary marks less-established players, while majors, wins and star
names mark elite players and the questions they receive. The classification
terms **describe the completed round**: complaints predict improvement, and
scores like "66" predict no improvement, through regression toward the mean.
Both kinds of information are already in the history and current-round
statistics. This explains the [player shuffle](player_shuffle.md) result: the
language signal is player-specific yet adds nothing beyond statistics.

## Largest errors

The ten largest validation errors (|residual| 6.9–8.3 strokes) are mostly
single-round collapses or exceptional rounds that the interview does not
foreshadow. Examples:
- a player calling the course "pretty easy" before scoring +7.9 against the field
- "The neck's fine. I'll do a little bit of work on it…" before a round 7.2 strokes better than predicted

One case is a **known timing error**. `asap:120596` (Lee Westwood, 2016 US Open)
is labelled as the interview after round 3, but says "Maybe I'll find it for the
third round". It is one of the three confirmed conflicts in
[data_audit.md](data_audit.md), so its target is the wrong round.

## Limits

Validation data was also used for tuning. Per-category tags are noisy (strategy F1 0.57; see [forward_looking.md](forward_looking.md#tagger-accuracy)).
Coefficients from correlated n-grams are descriptive, not causal. Transcript
reading covered the ten largest regression errors only.

## Reproduction

```bash
R=outputs/runs/2015_2025
uv run --extra models python -m models.interpret weights $R/mlp_regression_answers_current_history_all --output outputs/interpret/weights_mlp_regression
uv run --extra models python -m models.interpret weights $R/mlp_classification_answers_current_history_all --output outputs/interpret/weights_mlp_classification
uv run --extra models python -m models.interpret residuals $R/regression_current_history_all --model combined_tfidf_qa --output outputs/interpret/residuals_combined_tfidf_qa
uv run --extra models python -m models.interpret coefficients $R/regression_current_history_all --model tfidf_qa --output outputs/interpret/coef_regression_tfidf_qa
uv run --extra models python -m models.interpret coefficients $R/classification_current_history_all --model tfidf_qa --output outputs/interpret/coef_classification_tfidf_qa
```
