# Tournament scheduling exception screening

Imported from the user on 2026-12-02 alongside `pga_tournament_exclusions.csv`. The CSV has 325 unique inventory event keys and ESPN IDs, with 95 `yes` and 230 `no` flags. Its identifiers and counts were checked against the project's event inventory; its historical findings were not independently re-researched during implementation. The 325 events are the supplied project inventory, not every PGA TOUR tournament held in these years.

The user's supplied methodology follows:

> Our initial interview-to-round matching approach assumes that each tournament follows a consecutive daily round schedule beginning on its recorded start date. To identify potential violations of this assumption, we conducted an AI-assisted audit of all 325 tournament-year events from 2015 through 2025 using PGA Tour reports, historical tournament records, and contemporaneous news coverage.
>
> Each tournament was investigated for overnight round suspensions, postponed rounds, multiple rounds played on the same calendar day, extended tournament finishes, cancellations, and discrepancies between recorded and actual competition dates. Same-day weather delays that did not alter the date-to-round mapping were not considered exclusion conditions.
>
> The audit identified 95 tournament-year events (29.23%) with reported scheduling or date-mapping exceptions. To reduce potential errors in matching interview transcripts to current-round scores and next-round performance targets, we constructed an exclusion list at the tournament-year level. The remaining 230 events (70.77%) had no confirmed scheduling exceptions identified during the audit.
>
> This screening approach prioritizes label reliability over data retention while avoiding individual transcript verification. However, undetected scheduling exceptions may remain, and the identified exceptions indicate potential rather than verified interview-level mismatches. Supporting sources could not be fully recovered for some historical findings, so the exclusion list should be treated as a heuristic data-quality filter.

## Interpretation in code

- `yes` removes that event's prediction examples when `tournament_filter="screened"`.
- `no` means no confirmed scheduling exception was identified in the supplied screen. It does not verify individual interviews, prove an event uninterrupted, or override other eligibility exclusions.
- `all` means all already-eligible events in the selected snapshot, including those flagged by this scheduling screen. It never adds previously absent events.
- The filter does not relabel interviews, modify human validation records, rebuild historical scores, reassign event splits, or evaluate later years automatically.
- The list contains no recoverable per-event citations or reasons; none have been invented. Preserved source bytes and per-run hashes identify exactly which heuristic decisions were used.
