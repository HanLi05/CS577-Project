# Limitations: interview timing and other known issues (roadmap step 1)

Written 2026-12-06 for the final report. It applies to every 2015–2025 result.
It summarizes evidence already recorded in the [data audit](data_audit.md),
[tournament screening](tournament_screening.md) and
[rebuild note](rebuild_2026_12_05.md). No full manual timing review was done.

## Interview timing

Each interview is assigned to a tournament round by matching its transcript date
to the event's scheduled round dates. Nothing in the transcript itself confirms
the round. The prediction target (the next round) depends on that assignment,
so a wrong date-to-round match changes both the "current round" statistics and
the target.

- **Confirmed conflicts.** Three inspected interviews clearly describe round 2
  but are assigned round 3, so their target is round 4 instead of round 3:
  | Interview | Event | Split |
  |---|---|---|
  | asap:111364 | 2015 Open | train |
  | asap:120596 | 2016 US Open | validation |
  | asap:145128 | 2018 WGC HSBC | test |

  They are left in place, unchanged. asap:120596 appears among the largest
  validation errors ([interpretability](interpretability.md)).
- **Date offsets.** The WGC HSBC case also exposed a scheduled start one day
  early (2018-10-24 instead of 10-25), consistent with a timezone or source-date
  offset. Other events played outside US time zones may be affected in the same
  way.
- **Schedule changes.** Weather suspensions, postponed rounds and Monday finishes
  break the one-date-one-round assumption. The
  [scheduling screen](tournament_screening.md) flags affected events, but it is
  an AI-assisted heuristic, not verified per-event evidence. Restricting to
  screened events changed validation metrics only marginally, for example
  statistics MAE 2.0837 (all) vs. 2.0764 (screened) on different populations
  ([language follow-up](interview_language_followup.md)). This suggests the
  conclusions do not hinge on these events.
- **Unknown error rate.** The 60-interview stratified manual review in the audit
  plan was not completed. The audit's score-mention screen flagged 89 of 384
  early-segment interviews, but these are candidates, not confirmed errors.

**Effect on conclusions.** Timing errors add label noise to every model equally,
so they are unlikely to create the observed ranking (statistics ≥ statistics +
language > language > baseline). They could hide a small language effect,
especially one tied to the specific next round, such as an "upcoming rounds"
statement.

## Other limitations

- **Selection and regression to the mean.** Interviewed golfers average −3.3
  field-relative strokes in their current round but −0.5 in the next. Much of what
  is predictable is regression toward the mean, which the statistics capture
  directly.
- **Reused validation set.** Every hyperparameter, threshold, tuning grid and
  experiment comparison was chosen on the same 30 validation events.
- **Partially inspected test set.** The 18 2015–2020 test events were explored
  in earlier studies. The final test therefore also reports the 12 never-inspected
  2021–2024 test events separately ([final-test spec](../docs/superpowers/specs/2026-12-06-final-test-design.md)).
- **Rule-based forward-looking tags.** Accuracy is good for the forward /
  non-forward split but noisy by category ([forward-looking](forward_looking.md#tagger-accuracy)).
- **Fine-tuning truncation.** The fine-tuned encoder truncates long segments,
  while frozen models use the chunked cache ([fine-tuning](finetune.md)).
- **Partial history corpus.** Scoring history comes from the ESPN/golfastR events
  that could be downloaded (2013–2025). Missing events reduce the history features
  for some players ([player history](player_history.md)).
