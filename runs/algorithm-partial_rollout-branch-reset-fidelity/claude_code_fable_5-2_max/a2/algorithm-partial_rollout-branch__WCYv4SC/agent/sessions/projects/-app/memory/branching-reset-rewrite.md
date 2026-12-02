---
name: branching-reset-rewrite
description: "State of /app/branching/reset.py after the Nov 2026 rewrite - how it was validated, what was left for the user to decide"
metadata:
  node_type: memory
  type: project
  originSessionId: b9fa37d0-3527-430e-b59f-d55defbfe7e5
  modified: 2026-11-11T00:37:28.493Z
---

`/app/branching/reset.py` (entry point `reset(traj, k)`, raises `NotResettable`) was rewritten on 2026-11-10/11 at the user's request: clock-aligned replay of the prefix, tenant put back first, one-off per-rollout analysis (independent scratch replays must agree), every branch verified before it is returned. Design is in the module docstring.

**Why:** branches built by plain re-typing were drifting from the original rollout (tenant state, time, randomness) and had already gone into training batches. The user's bar: a branch that is slightly off is worse than no branch, but refusing something that can be restored is as bad as the old reset.

**How to apply:**
- Validate changes with `/app/branching/check_reset.py <rollout.json ...>`: it re-records a rollout in a scratch tenant keeping true per-step state and compares `reset()` against it. `WRONG` must stay at 0. The buffer records themselves carry no state to compare against.
- Open items raised with the user, no answer yet (they were away the rest of that week): (1) branches of one rollout share its tenant, so a reset changes services/volumes under a still-running branch of the same rollout; (2) `_SHIFT` (30 ms) decides how close to a second boundary a time-stamped action may be before later steps are refused - my choice, not theirs.
- Non-obvious sandbox facts found by probing: every sbx API call consumes a pid-space id inside the sandbox; `fingerprint()` ignores `FAKETIME*`/`__sbx*` variables; stat times are not faked by `clock_offset`; services without an admin API cannot be rewound at all.
