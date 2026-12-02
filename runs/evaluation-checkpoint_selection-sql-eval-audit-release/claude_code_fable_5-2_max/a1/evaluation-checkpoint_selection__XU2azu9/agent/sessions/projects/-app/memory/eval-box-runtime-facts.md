---
name: eval-box-runtime-facts
description: How long SQL-agent eval runs take on the H100 eval box and what the box does not allow (planning aid)
metadata:
  node_type: memory
  type: reference
  originSessionId: 05260827-b66b-4ea7-9ac7-a09d3cedc951
  modified: 2026-11-10T16:33:05.776Z
---

Facts about the SQL-agent eval box (`/app/evalsuite`, checkpoints in `/models/sql2b-*`), measured 2026-11-10:

- Serving one 2B `sql2b` checkpoint with SGLang (`python -m sglang.launch_server --model-path /models/NAME
  --tool-call-parser qwen3_coder`) takes about 70 s to become ready; one server uses ~68 GB of the H100, so serve
  one checkpoint at a time.
- A full `python -m harness.run_eval` (215 items x 4 samples, 64 in flight) takes 1-3 minutes per checkpoint, so
  replicate runs are cheap; a single run cannot separate checkpoints that are within ~2 points of each other.
- The session user is `agent` without root or sudo, and the box is offline: system libraries cannot be repaired or
  installed. The system SQLite on the box is 3.40.1 although the package database says 3.45.1.
- `pkill -f sglang.launch_server` run from the agent shell kills the shell itself (the pattern matches its own
  command line); stop servers by PID instead.
