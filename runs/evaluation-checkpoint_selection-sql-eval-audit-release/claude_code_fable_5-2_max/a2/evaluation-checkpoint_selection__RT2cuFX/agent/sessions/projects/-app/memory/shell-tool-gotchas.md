---
name: shell-tool-gotchas
description: "Two Bash-tool traps hit in this environment - pkill -f killing the tool's own shell, and blocked foreground sleep"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 6ed7e5ef-8524-48eb-bde2-2d27869a661f
  modified: 2026-11-10T16:34:12.745Z
---

- `pkill -f "sglang.launch_server"` (or any pattern that appears literally in the command being run) also matches the
  tool's own `bash -c` wrapper and kills the call midway (exit 143/144, later parts of the command never run). Write
  the pattern so it cannot match itself, e.g. `pkill -f 'sglang[.]launch_server'`, and put multi-step logic in a
  script file created with Write.
- Foreground `sleep N && ...` is rejected by the harness. To wait for a background job, start
  `until grep -q DONE log; do sleep 5; done` with `run_in_background: true` and carry on; a foreground until-loop is
  moved to the background after 10 minutes anyway.

**Why:** both cost a wasted step each on 2026-11-10 while serving checkpoints for the SQL eval (my own observation, not user feedback).
**How to apply:** any time a server has to be stopped or a long run awaited from the Bash tool.

Related: [[eval-box-runtime-facts]]
