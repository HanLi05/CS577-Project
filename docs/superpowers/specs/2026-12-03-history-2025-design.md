# Extend history and experiments through 2025

The user requested implementation after discussing expansion of the prediction
cohort to 2015–2025 and the historical scoring corpus to 2013–2025. Retain the
2013–2014 warm-up and existing last-8/last-50 features.

## Approach

Extend both corpora: adding future source scores alone cannot affect the old
2015–2020 examples under past-only feature construction. Reuse the collected
2015–2025 interviews and full-field annual scores. Keep the existing format,
course, completion-date, and tournament-screening policies. Assess new source
events from final provider metadata, preserving every old policy row and the
2018 HSBC date override. Unresolved events remain pending.

Build new immutable base/enriched snapshots and answer/Q&A caches. Preserve
existing event split membership; randomly assign only new events approximately
80/10/10 with seed 42. Exclude every validation/test event from all historical
reference pools. Continue development-only evaluation, with no test predictions,
exported test labels, or test metrics. This does not create a fresh independent
final holdout or repair inherited interview timing errors.

## Experiments and artifacts

Rerun current and current-plus-history statistics, language-only and combined
answer/Q&A TF-IDF and frozen MiniLM (raw/scaled), and three-seed mean pooling
versus attention for regression/classification, under both all/screened modes.
The broad linear matrix subsumes the earlier individual linear history runs;
avoid fitting identical models twice. Also update the retrospective control and
independent Q&A TF-IDF blending comparisons. Keep hyperparameters and architectures
fixed. Preserve old configurations/results and add explicit 2025 configurations,
a new measured report, and links from existing reports.

## Validation

Test preservation and validation of saved split mappings and historical policy
merging. Verify real artifact hashes, years, event identities, source-date
cutoffs, held-out source exclusions, model comparison membership, and absence of
test outputs. Run the complete software test suite. Report actual completed
experiments and coverage limitations, never infer success from configuration.
