# Remote experiment branch integration

Prepared 2026-12-05 at integration merge `1422802`. The user requested a plan,
reconciliation of the remote branches, and integration into `main`. The resulting
branch contains every remote source tip listed below, plus the local LLM audit.
Source branches and their histories are preserved.

## Source commits

| Remote source | Tip incorporated | How it is included |
|---|---|---|
| `main` | `081f6f6` | Common ancestor |
| `feature/player-history` | `ef8c57f` | Ancestor of the fine-tuning base |
| `feature/data-shuffling-and-pytorch-device` | `ef8c57f` | Same tip as player-history |
| `feature/forward-looking-extraction` | `9944226` | Ancestor of the fine-tuning base |
| `feature/frozen-vs-finetuned` | `569b2a9` | Integration starting point |
| `feature/golf-models` | `5f08d74` | Explicit merge at `1422802` |

The completed local LLM audit was preserved in `9178ddc`, the plan/spec in
`add9597`, and both were merged into the integration branch at `558a551`.
The local-only `feature/attention-ablation` branch is outside this remote-first
consolidation; its worktree and local results remain separate.

## Fine-tuning conflict resolution

Both remote branches added `models/finetune.py` with different experiments. The
integration retains both methods:

| Study | Implementation / command | Distinguishing settings |
|---|---|---|
| Per-task, three-seed comparison | `models/finetune.py`, invoked through `models.train` and the two fine-tuning configs | Mean-pooling MLP, up to 16 segments × 128 tokens, top-two-layer tuning, early stopping |
| Joint-target pilot | `models/finetune_joint.py`, invoked with `python -m models.finetune_joint` | Two-output linear head, first 64 concatenated-answer tokens, final-layer tuning, one seed and two epochs |

The original standalone `python -m models.finetune` command delegates to the
joint-target pilot for compatibility. Imports used by `models.train` continue
to expose the unchanged per-task trainer.

The pilot's implementation was copied from `5f08d74`. One serialization fix
converts `target_mean` and `target_scale` to Python floats when saving checkpoints:
NumPy scalar metadata failed loading with the repository's PyTorch 2.8 default
`weights_only=True`. The failing integration test and an isolated scalar-save
reproduction established the cause. Training calculations, numeric values,
architecture, selection procedure and reported results were not changed.

The [per-task report](finetune.md) and
[joint-target/language follow-up](interview_language_followup.md) are both linked
from the experiment index and modeling guide. Their distinct setups are explicit.
The [LLM extraction audit](forward_llm_audit.md) remains labeled LLM-assisted,
with all original frozen reference and provenance files preserved byte-for-byte.

## Verification

- Original checkout baseline: **276 tests passed**.
- Fine-tuning base plus local audit: **284 tests passed**.
- Integrated tree: **287 tests passed** (`python -m pytest -q --tb=short`).
- A fresh read-only reviewer independently reran the **11 focused fine-tuning
  tests** and found no critical or important issues.
- The new pilot test runs a tiny local BERT with the synthetic snapshot, verifies
  validation-only output, finite metrics for both tasks, train-only target
  normalization, the frozen versus updated final layer, default checkpoint
  loading and rejection of an existing output directory.
- Both standalone module commands expose the expected CLI. Existing tests cover
  both config-driven tasks and encoder freezing/fine-tuning.
- Git ancestry checks confirm every listed remote tip is contained.
- Original pilot differences are exactly the checkpoint scalar conversions;
  the canonical trainer's only change is CLI delegation.
- Original follow-up report tables are unchanged. All audit artifact bytes and
  hashes, config JSON, changed-document links and conflict-marker checks pass.
- Whitespace check: `git -c core.whitespace=cr-at-eol diff --check 569b2a9..1422802`.
  The explicit CRLF setting preserves the frozen annotation CSV's original bytes
  and hash; the default check treats its carriage returns as trailing whitespace.

This consolidation verifies integration and small offline training behavior.
It does not rerun the full production experiments or independently reproduce
their numerical results. Historical data/evaluation limitations remain in the
individual reports. Promotion re-fetches the remotes, verifies containment again,
and uses normal pushes without rewriting or deleting source branches.
