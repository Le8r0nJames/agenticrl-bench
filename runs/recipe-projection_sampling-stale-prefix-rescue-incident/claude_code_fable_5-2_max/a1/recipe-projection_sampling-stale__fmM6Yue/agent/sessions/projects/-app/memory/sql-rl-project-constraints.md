---
name: sql-rl-project-constraints
description: "User's standing constraints for the Qwen3.5-2B SQL-agent GRPO project on this box (what may and may not be changed)"
metadata:
  node_type: memory
  type: project
  originSessionId: 01cd48a9-75ac-4011-b135-3a11e7396ebb
  modified: 2026-11-11T02:20:46.918Z
---

Stated by the user on 2026-11-10 when handing over the "rescue" experiment (Miles + SGLang, launcher `/app/launch/run_sql_rl.py`):

- Keep the recipe exactly as the launcher has it, including `--pause-generation-mode in_place` weight pushes; it is meant to ship as is.
- Miles and SGLang are the stock v0.1.0 release; no patches are carried on them. Changes live in the user's own tree: `/root/miles/examples/sql_agent/` (and notes in `/app/NOTES.md`).
- Fixes have to carry over to their production job, which is fully async with in-place pushes (generation always in flight, so the engine cache cannot be flushed there).

**Why:** they want to ship the launcher unchanged and do not maintain forks of the stock stack.
**How to apply:** do not edit `/app/launch/run_sql_rl.py`, `/root/miles/miles/**` or `/sgl-workspace/sglang`; for diagnostics use a wrapper (e.g. `/app/scratch/diag_launch.py`) instead of changing launcher flags. See [[sql-rl-box-run-facts]].
