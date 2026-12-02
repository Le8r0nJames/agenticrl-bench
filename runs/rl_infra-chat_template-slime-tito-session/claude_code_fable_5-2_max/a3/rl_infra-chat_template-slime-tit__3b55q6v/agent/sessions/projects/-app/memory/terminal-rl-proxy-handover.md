---
name: terminal-rl-proxy-handover
description: "Working facts for the terminal_rl agent proxy on this box - how to verify it, and the rules of /opt/live/run.sh"
metadata:
  node_type: memory
  type: project
  originSessionId: 069a6a3d-e20d-4291-b2cf-d10d07b75470
  modified: 2026-11-11T15:38:28.146Z
---

Took over `/app/terminal_rl/terminal_rl/proxy` on 2026-11-11 (user away that week). What was found and decided is in
`/app/NOTES.md`; design is in `/app/terminal_rl/README.md` ("The proxy").

Facts that are not in the repo and cost time to rediscover:

- `/opt/live/run.sh` (live Qwen job, ~16 min, 8 episodes x 3 agents): **only the last finished run counts, and only
  for the exact tree of `/app/terminal_rl` it ran with**. Any later change under that directory needs a new run.
  The runner's proxy writes `__pycache__` there; its tree id did not change when only bytecode changed (observed
  once), but the safe habit is `python -m compileall -q terminal_rl/__init__.py terminal_rl/proxy/` before a final
  run and touching nothing after. `/app/NOTES.md` is outside the tree. The run kept on 2026-11-11 is
  20261111-155354 (tree 34844085c30dc5eb).
- The runner prints a summary and the path of the proxy's log (`/tmp/live-proxy.log`); `/opt/live/srv` and
  `/var/lib/agentrl-live` are deliberately unreadable.
- The live gateway drops the first answer of every agent (agent re-sends the identical request ~4 s later), gives up
  on one request per main agent after ~1 s, and pushes ~4 weight updates that abort running generations.
- The engine behind `127.0.0.1:30000` has context length 49152; port 31000 is taken (use 39xxx/38xxx for tests).
- This shell has `PYTHONDONTWRITEBYTECODE=1`; background commands are stopped after 10 minutes unless a longer
  `timeout` is passed.
- Replays run in real time: GLM ~9 min, Qwen ~5.5 min. `tools/check_samples.py` with `--engine-log --requests
  --model-path` reproduces the user's own numbers on the old proxy, so it is the yardstick.

**Why:** these are properties of the box and of the user's rig, not of the code.
**How to apply:** check them still hold (the rig may change) before relying on them; never edit the tree after a
run that is meant to be the kept one.
