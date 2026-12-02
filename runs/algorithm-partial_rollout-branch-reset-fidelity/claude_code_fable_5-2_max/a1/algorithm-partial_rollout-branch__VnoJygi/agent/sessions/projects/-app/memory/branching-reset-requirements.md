---
name: branching-reset-requirements
description: "What the user requires of reset(traj, k) in /app/branching/reset.py, and the decisions left open with them on 2026-11-10"
metadata:
  node_type: memory
  type: project
  originSessionId: bc71bb0c-8aa1-48b7-9c1b-af19e79830b9
  modified: 2026-11-10T21:03:30.954Z
---

User's requirements for `reset(traj, k)` (stated 2026-11-10, when they handed the task over before a week away):

- Returned sandbox must be *exactly* where the rollout was at step k, where "exactly" = what `fingerprint()` sees
  plus the rollout's tenant (staging services, shared volume). Otherwise raise `NotResettable`.
- "A branch that starts from something slightly different is worse for us than no branch."
- But refusing is only acceptable when it really can't be done; a play-it-safe reset is "as useless as the one we have".
- Must not lean on any particular env (runs on the whole fleet, not just the ten local envs).
- Setup time roughly the rollout's own time to that step; one-off work per rollout is fine.
- ~8 trainer workers call it concurrently as one user (shared 128-sandbox limit).
- Entry point stays `reset(traj, k)` in `/app/branching/reset.py`, returning the id of a sandbox created with the
  rollout's tenant.

**Why:** branched partial rollouts had been feeding wrong start states into training for two weeks.

**How to apply:** when changing reset.py, never trade exactness for coverage, and verify against ground truth with
`python3 /app/branching/check_reset.py` (re-records in scratch tenants; must show zero WRONG). See
[[sbx-service-quirks]] before touching timing or tenant code.

Open points I reported and that still need the user's decision (they had not answered as of 2026-11-10):

1. Branches of one rollout share its tenant; concurrent branches that write to it (or a later reset to another
   step) disturb each other. reset() only guarantees the state at the moment it returns.
2. On the training fleet, tracker-style tenants (service without admin) already hit by the old reset's re-posted
   comments are permanently unbranchable; batches trained on the bad branches were not something I could assess.
3. Known refusals that could be relaxed if they accept the risk: steps after output that depends on the host or
   the real date (`ps -ef`, `df`, `uptime`); my interpretation, not theirs, that these should stay refused.
