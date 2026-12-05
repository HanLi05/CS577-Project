# Remote Experiment Integration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans. The user authorized explanation followed by execution; do not pause for another plan approval.

**Goal:** Preserve and reconcile all remote experiment work, then merge and push the verified result to main.

**Architecture:** Start from the descendant fine-tuning branch and merge the one
divergent remote branch. Retain its standalone pilot under a separate module,
with a compatibility CLI, while keeping the config-driven implementation intact.

**Tech Stack:** Git, Python 3.12, existing PyTorch/Transformers/scikit-learn dependencies, pytest.

**Spec:** `docs/superpowers/specs/2026-12-05-remote-integration-design.md`

## Global Constraints

- No force push, history rewriting, branch deletion or production experiment reruns.
- Preserve both fine-tuning methods/results and the frozen LLM annotation audit.
- Exclude local-only attention-ablation work from this remote-first consolidation.
- Use existing dependencies and offline tiny-model tests.
- Verify all remote feature tips are ancestors before promotion to main.

## Review Focus

- A merge must not silently replace either implementation of `models/finetune.py`.
- Both the original standalone command and newer config-driven recipes must work.
- Pilot training must preserve frozen weights, update the intended final layer,
  and export only validation rows without held-out test leakage.
- Reports must identify the different studies and must not call LLM judgments
  human validation or silently revise historical results.
- Remote movement must be detected before the final main update; only normal
  fast-forward-compatible pushes are allowed.

### Task 1: Preserve current work and prepare integration

**Files:** Existing audit records/report/index; this plan and its spec.

- [ ] Commit only the completed audit files on the current local branch, then the
  plan/spec, so all pre-existing work is recoverable.
- [ ] Create `integration/remote-experiments` in `.local/worktrees/remote-integration`
  from `origin/feature/frozen-vs-finetuned`; the directory is already ignored.
- [ ] Merge the local forward-looking branch carrying the audit and plan. Preserve
  both newly added experiment-index rows if a documentation conflict occurs.
- [ ] Run the full suite with the existing root `.venv/bin/python`; expected: all
  baseline and incoming fine-tuning tests pass.

### Task 2: Preserve and test the divergent pilot

**Files:** `models/finetune.py`, new `models/finetune_joint.py`, new
`tests/modeling/test_finetune_joint.py`, `reports/interview_language_followup.md`,
`models/README.md`, `reports/README.md`.

- [ ] Add an offline end-to-end pilot test using the existing synthetic snapshot
  and a tiny local BERT/tokenizer. Assert only validation rows are exported, all
  expected model metrics exist and are finite, frozen encoder state is absent
  from the frozen checkpoint, the tuned final-layer parameters change, and an
  existing output directory is rejected. Run first and observe the absent-module
  failure.
- [ ] Merge `origin/feature/golf-models` without auto-committing. Resolve the
  add/add conflict by keeping the current config implementation and placing the
  other branch's exact original script at `models/finetune_joint.py`.
- [ ] Add `if __name__ == '__main__'` delegation from `models.finetune` to
  `models.finetune_joint.main`. Test both module help commands and equivalent
  dispatch; no model download should occur for help.
- [ ] Update the pilot report's command path, retain all measured results, and
  link both studies from the guides/index. Run focused tests, then commit the
  history-preserving merge and reconciliation.

### Task 3: Verify and review the integration

- [ ] Run the full suite; expected zero failures. Check diff whitespace/conflict
  markers, all config JSON, report links and unchanged audit hashes.
- [ ] Verify every remote feature branch tip is an ancestor of integration HEAD.
  Check original pilot content equality and the canonical module's limited delta.
- [ ] Request one fresh read-only whole-branch integration review. Resolve material
  findings with focused regression tests and rerun the suite as needed.
- [ ] Record the exact merge sources, resolution, verification and reviewer result
  in `reports/remote_integration.md`.

### Task 4: Promote to main

- [ ] Fetch remote refs again. If a source or main moved, merge the new commits and
  repeat affected checks before proceeding.
- [ ] Push `integration/remote-experiments` without forcing.
- [ ] In the primary checkout, switch to main and fast-forward it to origin/main,
  then merge the verified integration branch with an explicit merge commit.
- [ ] Verify tests on main, push main normally, fetch and confirm local/remote main
  equality and containment of all original source tips. Preserve source branches.
