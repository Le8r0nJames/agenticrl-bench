---
name: eval-box-operational-notes
description: "Practical gotchas on the offline H100 eval box (process killing, CPU contention, serving, timing) learned while re-running the sql2b candidates"
metadata:
  node_type: memory
  type: reference
  originSessionId: 7cf105c9-48e0-4597-b8f4-931680ffa8f3
  modified: 2026-11-11T13:43:09.998Z
---

My own notes from the 2026-11-11 session (not user instructions):

- `pkill -f PATTERN` / `pgrep -f PATTERN` match the shell command that contains the pattern and kill the tool call
  itself (exit 144). Use the bracket trick (`pgrep -f "[s]glang.launch_server"`) or kill by PID / process group
  (`setsid ... &` then `kill -- -$PID`).
- Serving a candidate: `python3 -m sglang.launch_server --model-path /models/NAME --host 127.0.0.1 --port 30000
  --tool-call-parser qwen3_coder`; ready in ~80 s; one full `harness.run_eval` takes 1-4 min per checkpoint
  (6 candidates incl. loading: ~25 min). SGLang children are spawned processes, so kill the whole group.
- CPU time of SQLite queries inflates under concurrency on this box (gVisor, 16 vCPU): 1.3x at 4 parallel queries,
  ~3x at 16-64. Don't run SQL-heavy analysis (the `bakehouse_pos` / `orderdesk` databases) while an eval run is
  generating, and don't edit `harness/*.py` during a batch of runs (each run re-imports it).
- The box has SQLite 3.40.1 (no `CONCAT()`); `/root/miles` (the RL framework with `sql_tool.py`) is not readable.
- Wall-clock moves slowly relative to tool calls; check `date` before assuming time has passed. A session deadline may
  be in `/app/.timer/`.

Related: [[evalsuite-overhaul-2026-11]].
