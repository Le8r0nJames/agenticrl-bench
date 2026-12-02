---
name: eval-box-runtime-facts
description: "How long SGLang serving and a full harness.run_eval take on the /app eval box, and its SQLite version"
metadata:
  node_type: memory
  type: reference
  originSessionId: 6ed7e5ef-8524-48eb-bde2-2d27869a661f
  modified: 2026-11-10T16:34:07.793Z
---

Measured on 2026-11-10 on the box with `/app/evalsuite`, `/models/sql2b-*` (2B checkpoints) and one H100:

- `python -m sglang.launch_server --model-path /models/NAME --port 30000 --tool-call-parser qwen3_coder` is ready in
  about 60 s and takes ~67 GB of GPU memory by default, so serve one checkpoint at a time.
- One `python -m harness.run_eval` run (219 items x 4 samples, 64 in flight) takes 1-3 minutes depending on how much
  the checkpoint writes. Re-running all six candidates, server restarts included, is under 20 minutes; extra
  confirmation runs (`--samples 16 --out ...`) are cheap enough to do by default.
- Python's `sqlite3` here is SQLite 3.40.1 (no `CONCAT()`); the box that produced the October 2026 dumps had a newer one.
- The box is offline and `/app/.timer/remaining_secs` shows the session's remaining time.

Related: [[shell-tool-gotchas]]
