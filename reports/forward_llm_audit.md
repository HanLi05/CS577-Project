# LLM-assisted audit of forward-looking extraction

Completed 2026-12-05. This audit compares the frozen `forward_lexicon_v1`
extractor with semantic labels supplied by the Codex assistant. **It is an
LLM-assisted audit, not human validation or an independent ground-truth study.**
The proposal's manual human evaluation was not completed.

On the 115 non-calibration examples, the extractor's union of five topic tags has
83.2% precision and 94.0% recall against the LLM topic judgments. Against a
separate judgment of explicitly future-oriented language, that same selection
has 56.8% precision and 94.7% recall. These are unweighted, sample-specific
agreement metrics: the audit supports describing the selection as a broad
topic filter, not a verified set of exclusively forward-looking statements.

## Procedure and reference definition

- The existing sampler selected 120 unique question-answer segments from the
  training split, with seed 42 and up to 20 from each of five predicted-category
  pools plus an unmatched pool. Segments selected earlier are removed from later
  pools and the final order is randomized. This is not a uniform population sample.
- Five examples (`s0000` through `s0004`) had already been discussed as assisted
  calibration examples. The primary analysis excludes them; all-120 results
  remain available as a secondary descriptive check.
- The rubric was saved before labeling. The assistant read question/answer text,
  labeled all 120 examples and recorded uncertainty and a rationale. The reference
  labels were saved and SHA-256 hashed before the rule predictions were opened.
  No reference labels were changed after revealing predictions.
- The assistant had seen study reports, category names, the generic tagging
  implementation and calibration discussion. Pattern contents and per-row rule
  predictions were not consulted during labeling. Shared design context means
  this is not an external independent annotator.
- Confidence means belief, assurance, trust or doubt in playing ability; happiness,
  favorable scores and hope alone do not suffice. Topic labels can describe past
  events, and questions count even if the answer denies or does not elaborate on
  the topic. Physical condition concerns the speaker, not another person's injury.
- A separate `future_oriented` label captures explicit prospective golf-related
  expectations or plans. It is not an original extractor category. The code's
  `any_forward` union is called **any topic** here to distinguish topic presence
  from temporal direction. Future orientation can still concern other players
  or event context; it does not establish personally predictive information.

## Primary results

All rows below use the same 115 non-calibration segments. TP, FP and FN are
relative to the single LLM reference; they are not independently verified errors.

| Rule output / reference | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Confidence | 22 | 16 | 6 | 0.579 | 0.786 | 0.667 |
| Physical condition | 11 | 13 | 0 | 0.458 | 1.000 | 0.629 |
| Preparation | 20 | 6 | 5 | 0.769 | 0.800 | 0.784 |
| Strategy | 16 | 8 | 10 | 0.667 | 0.615 | 0.640 |
| Upcoming rounds | 42 | 18 | 7 | 0.700 | 0.857 | 0.771 |
| Union of rules / any semantic topic | 79 | 16 | 5 | 0.832 | 0.940 | 0.883 |
| Union of rules / explicitly future-oriented | 54 | 41 | 3 | 0.568 | 0.947 | 0.711 |

The rules select 95 of these 115 segments. The LLM labels 84 as containing at
least one topic and 57 as explicitly future-oriented. There are 66 segments with
at least one per-category disagreement; union agreement can conceal disagreement
about which category applies.

## Examples of disagreements

| Sample | Rule behavior | LLM judgment |
|---|---|---|
| `s0006` | Tags confidence from pressure and upcoming rounds from expecting | Describes stress and an expected ball reaction during a completed round |
| `s0008` | Does not tag strategy | Describes deliberately choosing a landing target left of the flag |
| `s0021` | Tags physical condition from hurt | The harm is to the score, not the golfer's body |
| `s0024` | Tags confidence from feel comfortable | Discusses comfort with weather rather than belief in playing ability |
| `s0027` | Tags upcoming rounds from I'll | The phrase introduces a retrospective account of injury |
| `s0074` | Tags physical condition from my knee | The speaker is quoting another golfer's injury account |
| `s0099` | Tags physical condition from shoulders | Describes relief using a weight-off-the-shoulders metaphor |

These examples were examined after the references were frozen. They motivate
limitations of the existing filter; they were not used to revise its rules or
the reference labels in this audit.

## Uncertainty and sensitivity

The assistant flagged at least one judgment as borderline in 41 of the 115
primary examples. This is a substantial amount of ambiguity, not evidence that
LLM labeling is more reliable than human labeling. There was one annotation pass
and a consistency review, not multiple annotators or repeated independent runs.

As a predeclared sensitivity check, remove only rows flagged uncertain for the
particular category. For any topic, remove rows uncertain in any of the five
topics; for future orientation, remove rows flagged uncertain for that label.
These subsets differ and must not be compared as a common benchmark.

| Comparison | Remaining rows | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Confidence | 96 | 0.655 | 0.864 | 0.745 |
| Physical condition | 111 | 0.476 | 1.000 | 0.645 |
| Preparation | 110 | 0.864 | 0.826 | 0.844 |
| Strategy | 110 | 0.636 | 0.583 | 0.609 |
| Upcoming rounds | 105 | 0.722 | 0.886 | 0.796 |
| Any topic | 76 | 0.783 | 0.922 | 0.847 |
| Rule union / future-oriented | 112 | 0.559 | 0.963 | 0.707 |

The all-120 secondary analysis gives any-topic precision/recall/F1 of
0.830/0.943/0.883 and future-oriented precision/recall/F1 of 0.550/0.948/0.696.
Calibration inclusion does not remove the distinction between topic selection
and prospective content.

## Consequences for experiment 6

The already reported prediction results remain comparisons of the existing
heuristic subsets. This audit neither changes those scores nor demonstrates
that improving extraction would improve golf forecasts. Weak predictive gains
cannot be attributed solely to the absence of useful forward-looking signal:
the selected text mixes prospective, current and retrospective content.

Use **rule-selected topical subsets** or **heuristically identified
forward-looking content** in the write-up, disclose LLM-assisted annotation,
and state that the planned manual human check was not completed. The original
lexicon remains frozen. Any future revision should be versioned and its affected
prediction comparisons rerun; these labels would then be development evidence,
not an untouched evaluation of the revised extractor.

## Artifacts, provenance and verification

Versioned audit records are in
[`data/decisions/forward_llm_audit_v1/`](../data/decisions/forward_llm_audit_v1/):

- `rubric.json`: fixed semantic definitions, blinding procedure and analysis plan.
- `reference_labels.csv`: 120 LLM labels, source segment identifiers, uncertainty,
  calibration flags and rationales. No transcript text is duplicated in Git.
- `rule_predictions.csv`: the original rule outputs, revealed after labeling.
- `metrics.json`: primary, secondary and sensitivity counts/metrics.
- `disagreements.csv`: every per-category disagreement.
- `provenance.json`: source snapshot, sample, rubric and reference hashes.

The local full-text annotation file is
`outputs/audits/forward_v1_llm_2026_12_05/annotated_segments.csv`. The original
human annotation CSV remains unfilled and unchanged. Audit outputs contain no
new golf-performance predictions or test outcomes.

**Source limitation:** this sample uses the original local 2015–2025 transcript
snapshot, with `interviews.parquet` SHA-256
`39d51668b381d7d93a534764f157b6a4848a20c1a050ece60e24cc4eebdcfe73`.
It differs from the recollected transcript hash in the
[rebuild report](rebuild_2026_12_05.md). The prediction dataset hash is identical,
but that does not establish identical text or extraction behavior. This audit
does not directly validate the exact recollected text used in later experiments.

The frozen reference-label SHA-256 is
`4828fb5e47224eefbb6a8f6a968fd7f93b048aff82bcc3f9716339494ca87095`.
The extractor outputs were recomputed from the sampled text and matched the
saved key. Metrics were calculated from TP/FP/FN counts, independently checked
against scikit-learn, and the all-120 per-category metrics matched the existing
`models.forward.score_sample` implementation. The audit does not measure
population prevalence, annotator reproducibility or superiority to humans.
