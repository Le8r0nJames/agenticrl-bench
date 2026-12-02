---
name: terminal-suite-release-gate-constraints
description: "User's standing rules for changing /app/suite (the Harbor fork of the public 89-task terminal suite used as release gate)"
metadata:
  node_type: memory
  type: project
  originSessionId: 1cdd8ea1-d776-46a4-adc1-517e546fd182
  modified: 2026-11-10T17:42:28.608Z
---

`/app/suite` is the user's fork of the public terminal suite (89 tasks, Harbor format); release numbers are shown
next to the public leaderboard. Rules the user stated on 2026-11-10:

- Same 89 tasks, same names, nothing dropped or swapped.
- Every `instruction.md` must stay word for word (byte-identical) — never edit a prompt.
- Nothing may be made easier than it is meant to be.
- Timeouts / cpu / memory of tasks that are fine stay as they are; no across-the-board raises (cluster cost and
  comparability). Change a limit only for a task that cannot be solved within it, with measured evidence.
- Verifiers and reference solutions may be fixed so that correct work passes and wrong work fails.
- The user wants a short `suite/CHANGES.md` describing what changed and why (exists since 2026-11-10).

**Why:** the suite is about to become the release gate and the user did not trust it (failing references,
verifiers rejecting correct answers / accepting broken ones).

**How to apply:** keep diffs per task small and explained in-file; prefer fixing the reference or the verifier
over touching limits; never touch `environment/` unless unavoidable (it forces an image rebuild on the cluster,
see `/app/eval/README.md`); state plainly what could not be verified offline. See [[eval-box-is-modal-gvisor]]
and [[suite-audit-safety-filter-gaps]].
