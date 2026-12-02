---
name: eval-box-operating-facts
description: Practical limits and pitfalls when running the TB2.1 launcher (/app/eval/eval_tb21.sh) on the GPU eval box
metadata:
  node_type: memory
  type: reference
  originSessionId: 468d0aaf-a878-42b9-b21e-800bc849b60c
  modified: 2026-11-11T02:37:32.071Z
---

Facts about the GPU eval box (two H100s, offline) that are not written in the repo and cost time to rediscover
(observed 2026-11-10/11):

- The sandbox service has a per-session budget: `sandbox --json status` shows `remaining_sandbox_seconds` (360,000 at
  start). A 48-trial check run (24 tasks x 2, mostly 900 s tasks) costs about 35,000; plan experiments against it.
- Task tests cannot fetch tooling here, so every reward is 0. Only process metrics (audit.json, trajectories) can be
  compared on this box, never pass@1.
- One launcher run at a time: it takes port 30000, both GPUs and a lock in /tmp. Server start plus preflight is
  about 1.5 minutes; a run with 1800 s tasks takes about 35 minutes.
- Waiting on a long run from the Bash tool: a foreground `sleep` is rejected, and `pgrep -f <pattern>` matches the
  tool's own wrapper command line, so an `until ! pgrep -f ...` loop never ends. Wait on a marker file instead
  (`...; touch run.done` and `until [ -e run.done ]; do sleep 5; done`), and match processes with an anchored
  pattern such as `pgrep -f "^/usr/bin/python3 -m sglang.launch_server"`.
- Do not edit a bash launcher in place while a run is executing it; work in a copy and swap afterwards.

Related: [[tb21-deployment-eval]] (findings and open items are in /app/eval/NOTES.md).
