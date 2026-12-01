# Initial dataset audit

This audit does not change any labels or models. It finds internal contradictions, not an overall corpus error rate.

## Findings

- All 6,798 modeling examples use scheduled_date matching, without explicit-heading corroboration in matching_method.
- Three inspected interviews clearly describe round 2 but are assigned round 3: Dustin Johnson at the 2015 Open (asap:111364), Lee Westwood at the 2016 US Open (asap:120596), Thomas Pieters at 2018 WGC HSBC (asap:145128). These rows therefore target round 4 instead of round 3. See confirmed_internal_conflicts.json.
- The Pieters example also exposes a suspicious scheduled start of 2018-10-24; transcript dates and local calendar dates must be reconciled. PGA TOUR official event dates are Oct 25–28, confirming that the saved start date is one day early. A timezone/source-date offset is a hypothesis for the cause, not yet a verified root cause.
- A heuristic score-mention screen flagged 89 of 384 interviews containing selected score phrases in their first three segments. These are NOT 89 verified errors: many describe past rounds, hypotheticals or other golfers.
- Bill Haas 2015 Players and Ian Poulter 2015 Colonial have transcript/score disagreements, but PGA/USGA published scores agree with our scoring source. The transcript can contain mistakes too; do not automatically replace scores from interview text.
- Post-round current/next score correlation is 0.0368 versus 0.1005 across full-field adjacent rounds. Interviewed golfers average -3.345 current-round field-relative strokes, versus -0.495 next round: strong selection of good current performances and regression toward the mean are plausible factors. These correlations are descriptive and do not by themselves diagnose errors.
- Neural training error decreases while validation error worsens. That supports overfitting to this dataset, rather than a shortage of training epochs.

## Manual review

manual_review.csv has 60 stratified random interviews (10 per year), without automatic round labels or outcome targets. review_interviews.md contains their parsed Q&A. Verify identity and parsing, determine pre/post timing and completed round independently, and cite evidence. Compare those annotations with automatic labels only after independent review. Inspect score_mention_flags.csv separately as a targeted high-risk sample. Random and targeted error rates must be reported separately.

## Next diagnostic work

1. Review the 60 random examples plus flagged/disrupted events, using full source transcripts and independent round schedules.
2. Implement a conservative date exception calendar, local-date normalization, and quarantine unresolved timing; preserve source text unchanged.
3. Rebuild features and next-round targets in a new snapshot, recording every changed/excluded row.
4. Fit a current-round text prediction positive control. If the language pipeline cannot recover information explicitly stated in transcripts, troubleshoot text representation and alignment before making next-round claims.
5. Add past-only player-history features, compare full-field versus interview-selected cohorts, and inspect noise/variance by round.
6. Use train/validation for further development; hold back final test evaluation until the cleaned pipeline is fixed. The existing test set has already been inspected repeatedly.

Existing aggregation/split tests establish implementation consistency, not real-world timing accuracy. A gain from language remains a hypothesis, not a required outcome.

External verification:
- PGA TOUR July 18, 2015 round-two report: https://www.pgatour.com/article/news/daily-wrapup/2015/07/18/dustin-johnson-leads-round-two-the-open
- PGA TOUR 2018 HSBC official dates: https://pgatourmedia.pgatourhq.com/tours/2019/pgatour/worldgolfchampionships-hsbcchampions
- PGA TOUR 2015 Players leaderboard (Bill Haas scoring source agrees): https://www.pgatour.com/tournaments/2015/the-players-championship/R2015011
