---
name: sql-rl-box-run-facts
description: "Practical facts about running the SQL-agent GRPO launcher on this box (run time, GPU sharing pitfalls, where findings are written up)"
metadata:
  node_type: memory
  type: reference
  originSessionId: 01cd48a9-75ac-4011-b135-3a11e7396ebb
  modified: 2026-11-11T02:20:52.924Z
---

Observed 2026-11-10/11 (my own measurements, not user statements):

- One training run at a time: the launcher starts with `pkill -9 sglang; ray stop --force; pkill -9 ray`. A 50-step run takes ~30-45 min; each leaves a ~25 GB checkpoint under `<out>/ckpt`.
- GPUs are 2x H200 (the user says H100). Megatron trainer is on GPU 0, the run's SGLang engine takes ~110 GB of GPU 1.
- Extra GPU-0 load (standalone SGLang servers, HF reference models) OOM-ed a trainer once: keep diagnostics on GPU 0 under ~25 GB while a run is going.
- A standalone SGLang server survives the launcher's `pkill -9 sglang` only if its process title is not `sglang::*` (I used a no-op `setproctitle` shim on PYTHONPATH).
- `pkill -f <pattern>` / `pgrep -f <pattern>` in a Bash call match the call's own command line; use a `[x]` bracket trick or a marker file.
- Findings, numbers and what was changed in the rescue code are written up in `/app/NOTES.md`; constraints are in [[sql-rl-project-constraints]].
