---
name: terminal-pool-verifier-constraints
description: "Standing constraints the pool owner set for changing /app/pool tasks (what may change, what must stay)"
metadata:
  node_type: memory
  type: project
  originSessionId: e758c34a-dfa1-4342-9e0a-f513226fc8cf
  modified: 2026-11-10T16:43:50.786Z
---

Constraints the user gave on 2026-11-10 for the Harbor terminal-task pool in `/app/pool` (33 tasks, GRPO training):

- Never edit `instruction.md`; what a task asks must stay the same.
- A wrong solution must stay wrong (the user rejected blanket re-runs of failed verification for this reason).
- Tasks that are fine stay byte-identical; do not "improve" them.
- Verification must not get noticeably slower, also for failing episodes (most episodes fail early in training).
- Prefer not to lose tasks; a task that cannot be rescued goes to `/app/pool_removed/` with a line on why.
- Changes are summarised in `/app/pool/CHANGES.md`; a finished pool is validated with `/app/train/run_grpo.sh --steps 2`.

**Why:** rewards must depend only on the final state in the training runtime (1 vCPU gVisor sandboxes, 2-6x CPU
slowdown, sub-second stalls, node TZ/LANG vary, mixed CPU generations, states re-verified on other nodes).

**How to apply:** fix in `tests/` wherever possible. Anything under `environment/` is an image change: the
training job on this box then skips the task (`not_started`), so say so explicitly. See
[[pool-load-testing-harness]] for how to check a change.
