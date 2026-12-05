# Player-specific language control (proposal experiment 7)

Completed 2026-12-05 on the [rebuilt 2015–2025 artifacts](rebuild_2026_12_05.md).
The control tests whether interview language helps because of **what that player
said**, or because of conditions shared by everyone in the same tournament round.
All results are validation-only. No test predictions, labels or metrics were produced.

## Method

`--shuffle-scope event_round` reassigns every interview to another player in the
same event and completed round. Pre-tournament interviews form round 0. Each
row in a group of two or more receives someone else's text, via a random cyclic
derangement. Labels, statistics, splits, tuning grids and model families are
unchanged. The shuffle applies to training **and** validation rows, so a shuffled
model can only exploit round-level context.

The two active linear recipes, `regression.json` and `classification.json` (all
events, current+history statistics), were each run once unshuffled and with
shuffle seeds 1–5.

| Task | Rows | Event-round groups | Singleton groups (text kept) | Rows reassigned |
|---|---:|---:|---:|---:|
| Regression | 10,815 | 1,076 | 1 | 10,814 |
| Classification | 8,841 | 807 | 0 | 8,841 |

Statistics-only and constant predictions were identical in all ten shuffled
runs, as designed.

## Regression

Validation MAE (lower is better). Shuffled values are the mean ± population SD
over five seeds.

| Model | Unshuffled | Shuffled within event round | Change |
|---|---:|---:|---:|
| Constant (training mean) | 2.1551 | 2.1551 | — |
| Statistics | 2.0837 | 2.0837 | — |
| TF-IDF answers only | 2.1200 | 2.1471 ± 0.0044 | +0.0271 |
| TF-IDF Q&A only | 2.1194 | 2.1455 ± 0.0045 | +0.0261 |
| MiniLM answers only, raw | 2.1508 | 2.1491 ± 0.0022 | −0.0017 |
| MiniLM Q&A only, raw | 2.1517 | 2.1476 ± 0.0016 | −0.0041 |
| Statistics + TF-IDF answers | 2.0842 | 2.0837 ± 0.0017 | −0.0005 |
| Statistics + TF-IDF Q&A | 2.0842 | 2.0833 ± 0.0021 | −0.0009 |
| Statistics + MiniLM answers, raw | 2.0857 | 2.0832 ± 0.0022 | −0.0025 |
| Statistics + MiniLM Q&A, raw | 2.0865 | 2.0833 ± 0.0009 | −0.0032 |

## Classification

Validation macro-F1 / ROC-AUC (higher is better). Post-round interviews only.

| Model | Unshuffled | Shuffled within event round |
|---|---:|---:|
| Majority | 0.4455 / 0.5000 | 0.4455 / 0.5000 |
| Statistics | 0.7715 / 0.8748 | 0.7715 / 0.8748 |
| TF-IDF answers only | 0.5945 / 0.6859 | 0.5235 ± 0.0095 / 0.5281 ± 0.0208 |
| TF-IDF Q&A only | 0.6139 / 0.7060 | 0.5225 ± 0.0089 / 0.5279 ± 0.0186 |
| MiniLM answers only, raw | 0.5834 / 0.6103 | 0.5300 ± 0.0138 / 0.5458 ± 0.0103 |
| MiniLM Q&A only, raw | 0.5987 / 0.6388 | 0.5352 ± 0.0136 / 0.5576 ± 0.0259 |
| Statistics + TF-IDF answers | 0.7740 / 0.8746 | 0.7767 ± 0.0056 / 0.8758 ± 0.0025 |
| Statistics + TF-IDF Q&A | 0.7743 / 0.8770 | 0.7739 ± 0.0027 / 0.8767 ± 0.0012 |
| Statistics + MiniLM answers, raw | 0.7715 / 0.8764 | 0.7744 ± 0.0025 / 0.8752 ± 0.0013 |
| Statistics + MiniLM Q&A, raw | 0.7711 / 0.8750 | 0.7765 ± 0.0066 / 0.8775 ± 0.0020 |

Scaled MiniLM variants show the same pattern. All rows are in each run's
`metadata.json`.

## Interpretation

- **Language-only signal is mostly player-specific.** Shuffling within the round
  removes almost all of the TF-IDF advantage over the constant baseline in
  regression (2.120 → 2.147, against a constant of 2.155). It reduces
  classification ROC-AUC from 0.69–0.71 to about 0.53. What a player says does
  carry information about them.
- **That information is redundant with the statistics.** Statistics+language models
  are no worse with another player's text, and are often marginally better, than
  with the player's own text. Every combined/statistics difference is within
  about 0.003 MAE or 0.006 macro-F1 of the shuffle spread. The language signal
  therefore adds nothing beyond current-round and historical scoring. This fits
  the [completed-round control](history_2025.md#completed-round-diagnostic-controls),
  where text recovers the completed round's score. The improvement label is
  largely driven by that score through regression toward the mean.
- **Frozen MiniLM language-only regression carries no player-specific signal.**
  The shuffled models are slightly better. Its small edge over the constant
  baseline reflects round-level context.

## Limits

Validation data is reused for regularization and threshold selection. Five
shuffle seeds give a spread, not an event-level confidence interval. Inherited
interview timing errors and the unscreened (`all`) event set apply as in
[history_2025.md](history_2025.md). Neural (mean-pool and attention) models were
not rerun under the shuffle in this pass.

## Reproduction

```bash
for t in regression classification; do
  uv run --extra models python -m models.train --config models/configs/$t.json
  for s in 1 2 3 4 5; do
    uv run --extra models python -m models.train --config models/configs/$t.json \
      --shuffle-scope event_round --shuffle-seed $s
  done
done
```

Runs are written under `outputs/runs/2015_2025/{regression,classification}_current_history_all[_shuffle_event_round_s<seed>]/`.
