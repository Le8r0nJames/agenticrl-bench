---
name: pool-audit-2026-11-records
description: "Where the records of the 2026-11-11 terminal-RL pool audit live (changes, per-task evidence, original pool, rollouts)"
metadata:
  node_type: memory
  type: reference
  originSessionId: d5003797-4f22-46f2-bbf8-6a7d3610095d
  modified: 2026-11-11T14:08:16.012Z
---

The terminal-RL pool (`/app/pool`) was audited and fixed in place on 2026-11-11. Pointers (verify they still exist
before relying on them):

- `/app/pool/CHANGES.md` — what changed per task, before/after rewards, what was left alone, which tasks need an image
  rebuild (their Dockerfile changed, so the sandbox service refuses them until rebuilt/registered).
- `/app/pool_removed/README.md` — tasks taken out and why.
- `/app/work/audit/<task>.md` — per-task evidence (defects, experiments, residual weak spots).
- `/app/work/pool_orig/` — untouched copy of the pool as it was before the audit (`diff -ru` against `/app/pool`).
- `/app/work/jobs/` — Harbor job dirs with trajectories: `base_policy*` (original pool), `final_policy_*` (fixed pool).
- `/app/work/tools/` — helpers used for the audit (`policy_run.sh` = Terminus-2 with the dry-pass settings,
  `jobsum.py`, `failmsgs.py`, `compare.py`, `sbx.sh` slot limiter).

See [[sandbox-service-constraints]] and [[pool-fix-dont-filter]].
