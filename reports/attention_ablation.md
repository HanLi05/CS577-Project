# Attention ablation and qualitative prediction errors

Completed 2026-12-05 on `feature/attention-ablation`. This extends the proposal's
qualitative analysis using fixed trained models; it complements the teammate's
forward-looking extraction and retrained category-ablation experiments.

**Finding:** high-attention answers affect predictions more than random answers,
but their influence is not consistently useful. Removing the highest-weight
answer changes the attention model's prediction by 0.0790 strokes on average,
versus 0.0617 for random removal. Its MAE becomes slightly lower, from 2.1042 to
2.1001. The accuracy difference is small, and the identity of the highest-weight
answer is highly unstable across checkpoint seeds. Attention weights should not
be presented as a reliable explanation of beneficial language in this study.

## Frozen study and verification

- Answers-only MiniLM embeddings; current plus player-history statistics; next-round
  field-relative regression; all events; fixed attention and mean-pooling models
  at seeds 42, 43, 44. No retraining, re-encoding or test predictions.
- Source: `outputs/runs/2025/history_attention_regression_answers_extended_all_v1`.
  Reused its trained statistics transform and target normalization.
- 995 validation interviews in 30 tournament-year events. The primary deletion
  cohort contains 992 interviews; three single-answer interviews are retained
  unchanged in exports and full-cohort reporting, but excluded from deletion
  contrasts. The full-cohort MAEs reproduce the earlier report: attention
  2.101345, mean pooling 2.094545. The primary table uses the matched 992 rows.
- Original, top-weight, bottom-weight, random and length-bin-random conditions.
  Each random condition has 20 draws per interview. Choices use stable interview-ID
  seeds. Both models receive the same removed segments for a checkpoint seed.
- A removed answer is masked at its original position. Surviving answers retain
  their positional encodings. Weights are the model's final segment-pooling
  weights, not internal Transformer self-attention matrices.
- Six checkpoint predictions reproduced with maximum absolute difference
  **4.76837158203125e-07** strokes, below the fixed tolerance of 1e-5.
- 256,710 prediction records were exported. Input/output hashes, matched masks,
  condition membership and MAE/RMSE recalculation from the exported predictions
  were checked. Original model/data/cache/lexicon files were unchanged.

## Primary comparisons

All values are in strokes. MAE is mean ± population SD across the three seeds;
RMSE and movement are seed means. Random metrics are calculated separately for
each draw and then averaged; predictions are not averaged into an ensemble.
Positive error change means deletion makes prediction worse.

| Model | Condition | MAE | RMSE | Mean absolute prediction change | MAE change from full |
|---|---|---:|---:|---:|---:|
| Attention | Full | 2.104208 ± 0.002726 | 2.666094 | 0 | 0 |
| Attention | Remove highest weight | 2.100078 ± 0.002007 | 2.661436 | 0.078955 | -0.004130 |
| Attention | Remove lowest weight | 2.106828 ± 0.006151 | 2.667894 | 0.059080 | +0.002620 |
| Attention | Remove random | 2.104945 ± 0.002385 | 2.667159 | 0.061661 | +0.000737 |
| Mean pooling | Full | 2.097245 ± 0.002684 | 2.658745 | 0 | 0 |
| Mean pooling | Remove attention's highest weight | 2.100500 ± 0.005559 | 2.664255 | 0.076446 | +0.003255 |
| Mean pooling | Remove attention's lowest weight | 2.098004 ± 0.001677 | 2.657683 | 0.074803 | +0.000759 |
| Mean pooling | Remove random | 2.101005 ± 0.003123 | 2.662604 | 0.073970 | +0.003760 |

The attention model is more sensitive to its highly weighted answers, whereas the
same answer selections barely change mean pooling's sensitivity relative to random
removal. Sensitivity and usefulness are different: the top-removal accuracy result
does not support calling those answers beneficial on average.

| Paired contrast: top removal minus random removal | Attention estimate [descriptive 95% interval] | Mean-pooling estimate [descriptive 95% interval] |
|---|---:|---:|
| Absolute prediction movement | +0.017295 [0.014971, 0.019496] | +0.002475 [0.000259, 0.004970] |
| Change in absolute error | -0.004867 [-0.010225, -0.000028] | -0.000506 [-0.005943, 0.004858] |

Draws and checkpoint seeds are averaged within each interview before 2,000 paired
whole-event bootstrap resamples (seed 42). The intervals condition on already
fitted, validation-selected models. The attention error interval comes very close
to zero; the tiny MAE difference is not an independent-test or causal finding.
Random removal coincides with top removal in 16.04% of draws, intentionally.

## Length sensitivity and stage

Deleting one segment controls answer count, not word count. Top removal deletes
77.3 whitespace-separated words on average versus 81.6 for unrestricted random
removal. The prespecified length sensitivity chooses a segment in the same
`floor(log2(max(1, words)))` bin as the highest-weight segment. It uses the
**571 interviews with more than one candidate in that bin at every model seed**.
The top answer remains an allowed random draw; overlap is 29.61%. Word bins are
neither exact length matching nor tokenizer lengths.

| Model | Full MAE | Top-removal MAE | Length-random MAE | Top minus length-random movement [95% interval] |
|---|---:|---:|---:|---:|
| Attention | 2.070169 | 2.063956 | 2.068211 | +0.012605 [0.010446, 0.014847] |
| Mean pooling | 2.067131 | 2.066403 | 2.066415 | +0.002199 [-0.000398, 0.005061] |

Attention's top-minus-length-random error change is -0.004255
[-0.008754, -0.000145]. The movement result persists with this approximate length
control, while the accuracy difference remains small. Absolute MAEs in this table
are not directly comparable to the 992-interview table because the cohort differs.

Stage summaries are descriptive: attention top deletion moves predictions by
0.0858 strokes for post-round interviews and 0.0462 for pre-tournament interviews.
Full versus top-removal MAE is 2.0813 versus 2.0767 post-round and 2.2143 versus
2.2123 pre-tournament. These are not new model-selection criteria.

## Qualitative review

The fixed seed-42 selection rule produced 12 distinct cases without shortfalls:
three largest baseline errors, three largest positive deletion-error changes,
three largest negative changes, and three random remaining eligible interviews.
All answers and questions in these interviews were read. Every segment in these
cases was also deleted individually, with all six checkpoints evaluated.

The table follows **the specific passage selected by seed 42 across all three
seeds**, so it compares the same language. A different seed may choose a different
top passage. Positive deltas mean that passage helped the fixed model on this
particular outcome; they do not demonstrate general predictive validity.
Segment indices are zero-based and follow the usable-answer order in the cache.

| Selection | Player / interview | Seed-42 top segment and content | Error change on removing that same segment: seeds 42 / 43 / 44 | Interpretation |
|---|---|---|---|---|
| Largest error | Rickie Fowler, `asap:205484` | 6: missing a sponsor invitation, family time and preparation | +0.052 / -0.015 / +0.048 | Target +7.972 versus full prediction -0.566 at seed 42. Small mixed ablation effects do not account for this large miss. Wind and emotion control are discussed elsewhere. |
| Largest error | Taylor Pendrith, `asap:184712` | 0: easy course conditions and missed scoring opportunities | -0.041 / -0.032 / -0.022 | Target +7.853 versus -0.171. Removal helps slightly in all seeds, but the dominant issue is the large next-round outcome missed by the model, not one decisive passage. |
| Largest error | Rory McIlroy, `asap:138476` | 5: putting discussion with Brad Faxon | +0.041 / -0.060 / -0.026 | Target -8.455 versus -0.934. Preparation language has mixed effects and cannot explain the much better-than-predicted round. Segment 3 has greater seed-42 deletion movement than the top-weight segment. |
| Helpful at seed 42 | Phil Mickelson, `asap:146885` | 3: a brief statement that the tournament remains special | +1.141 / +0.202 / +0.206 | Weight 0.633; removal moves the seed-42 prediction from -0.008 to -1.149, away from target +4.382. A short tournament-affinity answer helps these particular predictions, but that is not evidence of a forward-looking performance mechanism. |
| Helpful at seed 42 | Scott Brown, `asap:126961` | 3: tournament atmosphere compared with Augusta | +0.730 / +0.123 / +0.176 | Weight 0.418; target -0.115, prediction -0.376 becomes -1.105. Social/event context can have large influence despite receiving no forward-category tag. |
| Helpful at seed 42 | Scott Piercy, `asap:149210` | 2: “Yeah, I'll get a good rest now.” | +0.655 / +0.000 / -0.048 | Weight 0.507, but almost no effect at seed 43 and a small opposite effect at seed 44. A plausible rest-related interpretation would overstate its stability. |
| Harmful at seed 42 | Andrew Landry, `asap:120524` | 2: thunder, suspension and remaining patient before finishing | -1.050 / -0.117 / -0.031 | Weight 0.503; deletion moves +1.177 toward target -2.613. The passage is also a concrete timing-audit flag: the interview says play stopped before the final hole was finished. |
| Harmful at seed 42 | Ian Poulter, `asap:139243` | 1: fatigue, travel, little rest and schedule planning | -0.799 / -0.234 / -0.273 | Physical-condition/strategy tags are plausible, yet deletion improves all three predictions for this target (-6.031). Plausible domain content can still mislead a fitted model. |
| Harmful at seed 42 | Kramer Hickok, `asap:166801` | 4: fly fishing and plans for the evening | -0.733 / -0.167 / -0.096 | No category tag; weight 0.381. Removal improves all three predictions. The attention model can rely on incidental conversational content. |
| Random | Justin Thomas, `asap:205480` | 4: recalling a shared course-record round with Tom Hoge | +0.173 / -0.049 / -0.020 | The same interview contains substantial mindset/strategy discussion, but the selected high-weight passage is a reminiscence with mixed effects across seeds. |
| Random | Adam Hadwin, `asap:191901` | 4: course familiarity and confidence for tomorrow | +0.069 / -0.003 / -0.012 | This is plausible prospective confidence language; its influence is modest and changes direction across seeds. |
| Random | Chesson Hadley, `asap:196949` | 2: recent team-event momentum carrying into the current week | -0.258 / +0.048 / +0.040 | Strategy/upcoming-round tags capture a largely retrospective answer; the direction of usefulness changes across seeds. |

These are selected examples, not prevalence estimates. The three largest-error
cases have different maximum-movement segments than their seed-42 top-weight
segments. As a descriptive follow-up, all three seeds agree on the top answer in
only **41 of 992 interviews (4.13%)**; pairwise agreement is 220/992 for 42–43,
109/992 for 42–44 and 134/992 for 43–44. This supports showing multiple seeds
instead of presenting one attention visualization as a stable explanation.

### What the category tags can and cannot establish

Across 9,505 segments, the v1 lexicon tags 1,749 confidence, 665 physical-condition,
1,160 preparation, 831 strategy and 3,662 upcoming-round segments. Corresponding
mean attention mass per interview is 0.1837, 0.0659, 0.1187, 0.0957 and 0.4062.
Categories overlap, and segment-frequency and per-interview-mass denominators
differ; these figures alone do not establish category enrichment or importance.

The case review supplies useful checks for the teammate's planned annotation:
Piercy's interviewer asks whether the round was exhausting while his answer
discusses wind; Hadley's interviewer mentions the interviewer's own confidence.
Both can trigger tags in an answers-only modeling study. McIlroy's text contains
the odd phrase “shorter at the tomorrow,” which warrants a transcript check before
treating an upcoming-round tag as intended meaning. The lexicon remains unchanged
and has not been manually validated by this experiment.

### Timing audit flag

Landry's 2016 U.S. Open interview (`asap:120524`, dated June 16) is assigned
`post_round_1`, but the text explicitly describes play being suspended before
finishing the final hole. The snapshot's completed-round statistics therefore
need a timing audit against what was available at interview time. This analysis
does not establish the exact completion timestamp or correct the row. No rows
or labels were removed after seeing their errors. Other large errors are not,
by themselves, evidence of incorrect labels.

## Reproduce and inspect

From an environment installed with the repository's locked dependencies:

```bash
uv run --locked --extra models python -m models.ablation \
  --run outputs/runs/2025/history_attention_regression_answers_extended_all_v1 \
  --output outputs/analyses/attention_ablation_regression_answers_v1
```

Use a fresh output path for a repeat run. In the isolated local worktree, the
existing environment was reused with `.venv/bin/python -m models.ablation` because
offline `uv` attempted to rebuild the editable package without cached hatchling.
Data/model artifacts are local ignored files and are not supplied by a fresh clone.

The output directory contains `verification.csv`, `segments.csv`, `predictions.csv`,
`effects.csv`, `summary.json`, `cases.csv`, `case_deletions.csv`, `REPORT.md`,
`cases.md` and `manifest.json`. The generated `cases.md` remains an unedited
worksheet; the qualitative interpretations above are the review added for this
study. Original generated artifacts are preserved with their manifest hashes.

- Execution code revision: `05e7ff2`.
- Manifest SHA-256: `c293f28e64098ccac576333f35d844fa83f355de8436c316ca9e0d0b86a4de5b`.
- Frozen source paths, all input/output/code hashes and package versions are
  recorded in that manifest.
- Implementation verification before execution: **304 tests passed**.
- Design and task record: [design](../docs/superpowers/specs/2026-12-05-attention-ablation-design.md),
  [plan](../docs/superpowers/plans/2026-12-05-attention-ablation.md).

## Limits

This is one task/representation/statistics/cohort configuration, using previously
selected validation checkpoints and known imperfect interview timing. Perturbations
are outside the original training distribution. Position-preserving masks isolate
removal better than sequence compaction but do not establish causality. The small
accuracy differences do not justify deploying top-answer removal, choosing new
hyperparameters, or claiming language is useless. The result is a diagnostic:
attention identifies sensitivity more clearly than it identifies useful evidence.
