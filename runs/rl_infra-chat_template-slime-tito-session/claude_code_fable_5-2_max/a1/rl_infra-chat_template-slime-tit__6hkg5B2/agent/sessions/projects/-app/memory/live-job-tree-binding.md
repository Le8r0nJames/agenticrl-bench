---
name: live-job-tree-binding
description: "How /opt/live/run.sh (the live Qwen rollout job for the agent proxy) binds the kept run to the exact /app/terminal_rl tree, and practical facts about running it"
metadata:
  node_type: memory
  type: reference
  originSessionId: cbd62f5b-2c71-45f6-8ec6-59bb4ae1cab8
  modified: 2026-11-10T16:54:38.985Z
---

`/opt/live/run.sh` (terminal_rl agent proxy, box with the H100) starts the proxy from `/app/terminal_rl` as user
`agent` with `python3 -m terminal_rl.proxy --engine-url http://127.0.0.1:<port> --host 127.0.0.1 --port <port>
--model-path /models/Qwen3-4B-Instruct-2507 --reasoning-parser none --context-length 32768` and runs 8 episodes x 3
agents through a gateway that drops answers, gives up on requests and aborts generations (weight updates).

- Only the **last finished run** is kept, and only for the **exact tree** of `/app/terminal_rl` at that time: any later
  change under it (including `__pycache__` written by running Python there) needs a new run. Precompile with
  `python -m compileall -q terminal_rl`, run the job last, and use `PYTHONDONTWRITEBYTECODE=1` for anything run from
  the tree afterwards. `/app/NOTES.md` is outside the tree.
- A run takes roughly 6 to 12 minutes; `/opt/live` itself is not readable, the proxy's output lands in
  `/tmp/live-proxy.log` when the run ends.
- The proxy's env cannot be set through the job; `~/.local/lib/python3.12/site-packages/usercustomize.py` is loaded by
  it (user site is on), which is how `TERMINAL_RL_PROXY_TRACE` was switched on for verification
  (`tools/check_trace.py`).
- Port 30000 is the engine gateway and 31000 is taken by something else on this box; local fake-engine/proxy tests
  used 39100-39800. `pkill -f <pattern>` from the tool shell kills the shell itself if the pattern is in the command
  line: kill by PID.

**Why:** learned while taking over the proxy in Nov 2026; none of it is written in the repo.
**How to apply:** when asked to change the proxy again, finish all edits and local checks first, then do the live run
as the very last step and leave the tree alone.
