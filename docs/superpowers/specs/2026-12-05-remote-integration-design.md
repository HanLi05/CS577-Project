# Remote experiment branch consolidation

The user requested inspection, an explanation of the merge plan, and execution
through integration into `main`. The plan was described in the conversation;
execution and the eventual merge/push are authorized by that request.

## Scope and approach

Preserve all commits from the remote feature branches in one integration branch.
Use `origin/feature/frozen-vs-finetuned` (`569b2a9`) as the starting point: it
already contains `origin/feature/forward-looking-extraction` (`9944226`),
`origin/feature/player-history` and `origin/feature/data-shuffling-and-pytorch-device`
(both `ef8c57f`), and `origin/main` (`081f6f6`). Merge the divergent
`origin/feature/golf-models` (`5f08d74`) rather than cherry-picking, preserving its
ancestry. Include the completed local LLM annotation audit. The local-only
`feature/attention-ablation` branch is explicitly outside this remote-first pass.

Alternatives considered: overwriting one fine-tuning implementation would lose a
published experiment; cherry-picking would preserve file changes but obscure
branch containment. A history-preserving merge with separate implementation names
retains both experiments and makes integration verifiable with Git ancestry.

## Conflict resolution

Keep `models/finetune.py` as the config-driven, per-task, multi-seed segment model
from `569b2a9`. Preserve the standalone two-output pilot from `5f08d74` byte-for-byte
as `models/finetune_joint.py`. The existing standalone invocation
`python -m models.finetune` will delegate to this pilot for compatibility, while
the newer experiment continues through `python -m models.train --config ...`.
Document `python -m models.finetune_joint` as the explicit pilot command and
distinguish the reports' architectures, token limits, seeds and training schedules.

## Constraints and completion

- Use an isolated integration worktree; first commit the existing audit without
  changing its frozen references, labels, lexicon or measured prediction results.
- No history rewriting, force push, branch deletion, dataset recollection or
  expensive production experiment reruns.
- Keep original experiment methods/results intact; only reconcile entry points,
  documentation and defects directly exposed by integration verification.
- Add an offline integration test proving the pilot works with current shared
  data/features/evaluation APIs and preserves frozen versus trainable behavior.
- Verify the full suite, both command entry points, frozen audit hashes and
  containment of every remote feature tip before promoting the integration.
- Run one fresh read-only review before merging into main. Re-fetch before
  promotion; incorporate any concurrent changes and revalidate if needed.
- Publish the integration branch, merge into `main`, verify the resulting tree
  and push normally. Honor branch protection if the remote requires a PR; do not
  bypass protections or claim a rejected update succeeded.
