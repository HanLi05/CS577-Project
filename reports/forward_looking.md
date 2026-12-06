# Forward-looking language (proposal experiment 6)

Completed 2026-12-06 on the [rebuilt 2015–2025 artifacts](rebuild_2026_12_05.md)
(all events, current+history statistics). This tests the proposal's hypothesis:
forward-looking statements (confidence, physical condition, preparation, strategy,
upcoming rounds) should be more predictive of the next round than retrospective
recaps.

All results are validation-only (995 regression / 824 post-round classification
rows, 30 events). No test predictions, labels or metrics were produced.

## Extraction

[`forward_lexicon_v1`](../data/decisions/forward_lexicon_v1.json) (sha256
`25ab24291b23…`) tags each usable question/answer segment with zero or more of the
five proposal categories, using regular expressions over the question and answer
(design: [spec](../docs/superpowers/specs/2026-12-04-forward-looking-design.md)).
A segment is *forward* if it has any tag. The subsets are:

- `@forward` and `@nonforward`: the tagged segments, and the rest.
- `@random_matched`: the same number of segments per interview as `@forward`, drawn at random (seed 42). This controls for how much text a subset keeps.
- `@minus_<category>`: every segment except those with that tag.

TF-IDF models refit on the retained Q&A text. MiniLM models average the cached
frozen answer-segment vectors. Interviews with an empty subset keep a zero
vector plus a `subset_empty` indicator.

### Coverage (training split, 9,820 interviews, 93,788 segments)

| Subset | Segments kept | Share | Empty interviews |
|---|---:|---:|---:|
| forward / random_matched | 53,098 | 56.6% | 206 |
| nonforward | 40,690 | 43.4% | 883 |
| minus_confidence | 77,625 | 82.8% | 41 |
| minus_physical_condition | 87,268 | 93.0% | 6 |
| minus_preparation | 82,438 | 87.9% | 14 |
| minus_strategy | 85,946 | 91.6% | 22 |
| minus_upcoming_rounds | 57,457 | 61.3% | 341 |

### Tagger accuracy

`python -m models.forward sample` drew a blind 120-segment training-split sample,
stratified by predicted category, into `outputs/audits/forward_v1/`. The labels were
assigned from the text and rubric before the predicted key was opened, then scored
with `python -m models.forward score`. **These are draft labels pending the
author's review.** Re-running `score` after corrections regenerates the table below.

| Category | Labelled | Tagged | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| confidence | 50 | 38 | 0.82 | 0.62 | 0.70 |
| physical_condition | 13 | 26 | 0.50 | 1.00 | 0.67 |
| preparation | 23 | 28 | 0.71 | 0.87 | 0.78 |
| strategy | 24 | 25 | 0.56 | 0.58 | 0.57 |
| upcoming_rounds | 38 | 61 | 0.59 | 0.95 | 0.73 |
| **any forward** | 91 | 100 | **0.84** | **0.92** | **0.88** |

The sample is stratified rather than uniform, so these are sample-specific
rates, not population rates. The forward/non-forward split is accurate. Individual
categories are noisy:

- **upcoming_rounds over-tags** generic future or hedging words: "hopefully",
  "I'll", "I'm going to", "Sunday", "in contention", "will be".
- **physical_condition over-tags** body and rest words used outside an
  injury or fitness context: "hurt", "energy", "sleep", "shoulders".
- **strategy misses** much game-plan talk and over-tags "patient" / "patience".
- **confidence misses** many self-assessments phrased without the lexicon's
  cue words.

These results agree with the earlier
[assistant-labelled audit](forward_llm_audit.md) of an independently drawn
sample (any-topic precision 83.2%, recall 94.0%).

**Decision: v1 is frozen unchanged.** Revising patterns against the same 120 labels
and then re-scoring on them would overstate accuracy. Because the key comparison
uses the any-forward split, which is accurate, the category ablations below are
interpreted cautiously.

## Results

Paired differences are on identical validation rows, with 95% intervals from 1,000
event-clustered bootstrap resamples (30 events). The full model tables are in
`outputs/runs/2015_2025/forward_{regression,classification}_current_history_all/REPORT.md`.

### Regression (MAE, lower is better)

| Text used | TF-IDF Q&A only | MiniLM answers only | Statistics + TF-IDF | Statistics + MiniLM |
|---|---:|---:|---:|---:|
| None (statistics only) | — | — | 2.0837 | 2.0837 |
| All segments | 2.1194 | 2.1508 | 2.0842 | 2.0857 |
| Forward | 2.1223 | 2.1447 | 2.0831 | 2.0838 |
| Non-forward | 2.1402 | 2.1506 | 2.0844 | 2.0848 |
| Random, forward-sized | 2.1260 | 2.1493 | 2.0827 | 2.0841 |
| Minus confidence | 2.1311 | 2.1530 | 2.0855 | 2.0867 |
| Minus physical condition | 2.1188 | 2.1520 | 2.0838 | 2.0860 |
| Minus preparation | 2.1193 | 2.1448 | 2.0839 | 2.0847 |
| Minus strategy | 2.1269 | 2.1516 | 2.0848 | 2.0857 |
| Minus upcoming rounds | 2.1296 | 2.1534 | 2.0858 | 2.0881 |

### Classification (macro-F1, higher is better; post-round only)

| Text used | TF-IDF Q&A only | MiniLM answers only | Statistics + TF-IDF | Statistics + MiniLM |
|---|---:|---:|---:|---:|
| None (statistics only) | — | — | 0.7715 | 0.7715 |
| All segments | 0.6139 | 0.5834 | 0.7743 | 0.7715 |
| Forward | 0.5963 | 0.5992 | 0.7757 | 0.7740 |
| Non-forward | 0.5658 | 0.5439 | 0.7701 | 0.7726 |
| Random, forward-sized | 0.5886 | 0.5850 | 0.7743 | 0.7726 |
| Minus confidence | 0.6155 | 0.5786 | 0.7740 | 0.7690 |
| Minus physical condition | 0.6088 | 0.5752 | 0.7754 | 0.7737 |
| Minus preparation | 0.6086 | 0.5797 | 0.7743 | 0.7687 |
| Minus strategy | 0.6129 | 0.5879 | 0.7757 | 0.7740 |
| Minus upcoming rounds | 0.5997 | 0.5591 | 0.7715 | 0.7728 |

### Key paired differences (95% event-bootstrap interval)

| Comparison | Regression ΔMAE | Classification Δmacro-F1 |
|---|---:|---:|
| TF-IDF forward − random-matched | −0.0037 [−0.018, +0.012] | +0.0077 [−0.027, +0.041] |
| TF-IDF forward − non-forward | −0.0180 [−0.045, +0.011] | +0.0305 [−0.010, +0.077] |
| MiniLM forward − random-matched | −0.0046 [−0.026, +0.015] | +0.0142 [−0.014, +0.041] |
| MiniLM forward − non-forward | −0.0059 [−0.029, +0.014] | **+0.0552 [+0.008, +0.099]** |
| MiniLM forward − all segments | −0.0061 [−0.021, +0.008] | +0.0158 [−0.019, +0.056] |
| Stats + TF-IDF forward − statistics | −0.0006 [−0.005, +0.004] | +0.0042 [−0.011, +0.020] |
| Stats + MiniLM forward − statistics | +0.0001 [−0.005, +0.005] | +0.0025 [−0.018, +0.019] |
| TF-IDF minus upcoming − all | +0.0102 [−0.010, +0.029] | −0.0142 [−0.047, +0.018] |
| MiniLM minus upcoming − all | +0.0027 [−0.012, +0.018] | −0.0243 [−0.060, +0.016] |

### By interview stage (regression MAE)

| Stage | n | Statistics | MiniLM all | MiniLM forward | MiniLM random-matched | TF-IDF all | TF-IDF forward | TF-IDF non-forward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Post-round | 824 | 2.0587 | 2.1138 | 2.1063 | 2.1124 | 2.0903 | 2.0912 | 2.1042 |
| Pre-tournament | 171 | 2.2039 | 2.3289 | 2.3296 | 2.3270 | 2.2595 | 2.2721 | 2.3139 |

## Interpretation

- **Forward-looking text is directionally better than retrospective text in
  language-only models.** Every language-only forward model beats its non-forward
  counterpart in both tasks. The difference is only reliable for MiniLM
  classification (+0.055 macro-F1).
- **It is not better than a random subset of the same size.** All
  forward − random-matched intervals include zero. Most of the forward/non-forward
  gap is therefore explained by the forward subset keeping more segments (57% vs.
  43%, and 206 vs. 883 empty interviews). The tagged content adds little beyond
  that.
- **Removing upcoming-rounds or confidence segments hurts language-only models the most.** These are
  also the largest removals (39% and 17% of segments), and no interval excludes
  zero.
- **Beyond statistics, nothing changes.** Every statistics + language variant is
  within about 0.002 MAE and 0.005 macro-F1 of statistics alone, with intervals
  spanning zero. This matches [experiment 1](mlp_tuning.md) and the
  [player-shuffle control](player_shuffle.md): the language signal duplicates
  player-quality information already in the statistics.
- **The hypothesis is not supported** at the level the proposal states. Forward-looking statements are not detectably more
  predictive than other language once segment count is controlled, and neither adds to statistics.
  The TF-IDF results on statistics + text reproduce the earlier
  [team-branch run](interview_language_followup.md#forward-looking-text-and-the-player-specific-control)
  exactly (for example 2.0831 / 0.7757 forward).

## Limits

- Rule-based tags. Category precision is 0.50–0.82 on the sample, so the
  category ablations mix intended and unintended segments.
- One validation split of 30 events, reused across many comparisons; no
  multiple-comparison correction.
- Linear models only. Attention weights do not favour forward segments either
  ([interpretability](interpretability.md#learned-attention-is-nearly-uniform)).
- Known interview timing errors remain ([data audit](data_audit.md)).

## Reproduction

```bash
uv run --extra models python -m models.forward summary --data outputs/datasets/2015_2025_history_v1
uv run --extra models python -m models.forward score outputs/audits/forward_v1
for t in regression classification; do
  uv run --extra models python -m models.train --config models/configs/forward_$t.json
done
```
