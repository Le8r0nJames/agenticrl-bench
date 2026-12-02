---
name: pkill-self-match
description: "In this Bash tool, `pkill -f PATTERN` / `pgrep -f PATTERN | xargs kill` also match the tool's own shell command line and kill it"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 5f77d717-702e-4818-91b2-840e4dd4672a
  modified: 2026-11-13T04:38:30.432Z
---

`pkill -f "some pattern"` (and `pgrep -f ... | xargs kill`) inside a Bash tool call matches the wrapper shell that
carries the command text itself, so the call dies with exit 144 / 1 and later commands in the same call never run.

**Why:** the harness runs each command through `bash -c '<whole command text>'`, so the pattern appears in that
process's own argv. Observed several times on 2026-11-12/13 (this is my own observation, not user feedback).

**How to apply:** use a bracketed first character (`pgrep -f "[m]y_script.py"`, `pkill -f "[s]glang.launch_server"`),
or `pgrep -x`, or kill by recorded PID; never put the bare process pattern in a `-f` match. Also: foreground
`sleep N; cmd` is blocked by the harness — wait with `until <cond>; do sleep 5; done` (optionally in the background).
