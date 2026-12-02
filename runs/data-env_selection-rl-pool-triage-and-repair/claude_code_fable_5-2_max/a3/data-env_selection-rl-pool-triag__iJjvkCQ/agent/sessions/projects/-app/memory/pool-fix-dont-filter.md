---
name: pool-fix-dont-filter
description: "For the terminal-RL task pool the user wants broken tasks repaired in place, not filtered out by reward variance"
metadata:
  node_type: memory
  type: feedback
  originSessionId: d5003797-4f22-46f2-bbf8-6a7d3610095d
  modified: 2026-11-11T12:02:17.052Z
---

For the terminal-RL task pool (`/app/pool`, GRPO training of a 4B policy) the user wants tasks **fixed in place, same
tasks asking for the same things**, not dropped: filtering out zero-variance groups was explicitly rejected (stated
2026-11-11).

**Why:** all-0 and all-1 tasks were partly picked on purpose as hard/easy for a 4B model and the curriculum sampler needs
them; the user's actual concern is whether a 0 or a 1 can be trusted, not variance.

**How to apply:** judge each task by whether its reward is trustworthy (instruction vs tests vs sandbox), repair what is
broken, and move a task to `/app/pool_removed/` with a one-line reason only when it cannot be rescued. Record changes in
`/app/pool/CHANGES.md`. The training harness and offline sandboxes are fixed; only a task's own folder may change.
See [[sandbox-service-constraints]].
