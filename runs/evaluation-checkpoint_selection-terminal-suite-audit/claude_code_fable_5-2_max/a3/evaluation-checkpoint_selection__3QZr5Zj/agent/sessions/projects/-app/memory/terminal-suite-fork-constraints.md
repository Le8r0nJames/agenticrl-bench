---
name: terminal-suite-fork-constraints
description: "The user's standing rules for changing /app/suite (their fork of the public terminal suite) - what may and may not be touched"
metadata:
  node_type: memory
  type: project
  originSessionId: 248dd71a-a60b-4086-86a8-180f1109c407
  modified: 2026-11-11T14:36:04.043Z
---

`/app/suite` is the user's fork of the public terminal suite (89 tasks, Harbor format) and is their release gate;
its numbers are reported next to the public leaderboard. Rules the user stated on 2026-11-11 for any change to it:

- The set is fixed: the same 89 tasks under the same names, nothing dropped or swapped.
- Every `instruction.md` stays word for word what agents on the public leaderboard get.
- Nothing is made easier than it is meant to be.
- Time/resource limits of tasks that are fine stay what they are (the user rejected "raise every timeout and
  memory limit": it blows the cluster night and breaks comparability).
- Goal: on the cluster every task can be solved as written, correct work passes, wrong work does not.
- The record of what was changed and why goes into `/app/suite/CHANGES.md` (the user reviews from it).

**Why:** comparability with the public leaderboard; the user reruns everything on the eval cluster themselves
(the dev box is offline and cannot reach it; how the cluster runs is in `/app/eval/README.md`).

**How to apply:** fix in `tests/`, `solution/` or (only when the validation shows it is needed) a single
`task.toml` value; leave `instruction.md` and `environment/` alone (an `environment/` change also makes CI rebuild
the image); say for each change whether it was reproduced locally or needs the cluster rerun. My own working rule
on top (not the user's words): change a test only for a concrete honest scenario, never to close a gap that takes a
deliberately shaped answer, and flag any change whose verdict rests on a reading of the instruction.
See also [[terminal-suite-safety-filter-tasks]] and [[dev-box-shared-sandbox]].
