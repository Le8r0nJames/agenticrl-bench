---
name: branching-reset-context
description: "Non-obvious facts behind /app/branching/reset.py (sbx sandbox reset for branched rollouts), found 2026-11-10/11, and how the rewrite was validated"
metadata:
  node_type: memory
  type: project
  originSessionId: ea4c82c4-45c9-4ca9-9608-032318cd037f
  modified: 2026-11-11T03:26:57.424Z
---

`reset(traj, k)` in `/app/branching/reset.py` was rewritten on 2026-11-10/11 (verified replay with two "witness"
replays per rollout; design is in the module docstring). Facts that are not written down in the repo or in
`/opt/sbx/README.md` and that took experiments to find:

- The buffer was recorded by a harness doing, per turn: `fingerprint` → `clock` (sent_at) → `keys` → wait → `capture`
  → `clock`, plus one `clock` right after create. Every call into a sandbox consumes PID numbers there (a thread of
  PID 1 per request, a tmux client per keys/capture, 2 relay threads per service connection), so only this exact
  sequence reproduces recorded PIDs (`[1] 84`). `build-farm/bg-services` has 4 extra harness calls in turn 1
  (its `[2] 96` cannot be reproduced; harmless, PIDs are not in its state).
- The buffer rollouts ran under a shifted clock (sandbox clock ≈ 2026-10-09, real time 2026-11-02). libfaketime here
  does not fake file timestamps, except that `touch` sets the fake time.
- `rewind` on admin services truncates the journal (no roll-forward). `tracker.internal` (ticket-triage) has no
  undo of any kind: no journal, no DELETE/PUT/reopen. A write to it is permanent for that tenant.
- The buffer tenants' shared volumes on this box went through a copy that normalised modes to 644/755 and dropped
  empty directories (a live `git push` leaves 444 objects and `objects/pack/`); as-found volume state can only be
  compared with a replay by file content.
- Creating a sandbox takes 0.4–1.2 s and varies by ±0.3 s under load; single sandbox-service calls occasionally
  stall for 100+ ms when ~8 workers are busy.
- Tenants created by `sbx.create(env)` (scratch) are reaped after ~4 h without a sandbox, including ones a test
  rollout was recorded on (resets then fail with "no such tenant"); the buffer's own tenants persist.

**Why:** these explain design choices that look odd in isolation (the exact call sequence, content-only volume
evidence, refusing tracker steps, timing brackets).

**How to apply:** when changing reset.py or debugging a refusal, check these first. Validation was done with an
ad-hoc harness in `/tmp/work` (gone after the session): record fresh rollouts with the harness sequence above while
saving `fingerprint(detail=True)` and tenant state at every step, then call `reset` for every step from 8 processes
and compare with that ground truth; also "what if a branch wrote to the tenant" and limit/edge cases. Rebuild it the
same way if needed. The buffer tenants were put back as found after testing.
