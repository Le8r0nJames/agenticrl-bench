---
name: shell-harness-quirks
description: "Quirks of the Bash tool in this sandbox that cost time during long-running GPU jobs (pgrep self-match, blocked sleep, 10-minute cut)"
metadata:
  node_type: memory
  type: reference
  originSessionId: b90e21d6-d892-4f7b-9369-fbc858785567
  modified: 2026-11-13T09:07:43.031Z
---

Observed on 2026-11-12/13 in the `/app` RL-training box (gVisor sandbox), while babysitting 16 hours of train/eval runs:

- `pkill -f PATTERN` / `pgrep -f PATTERN` also match the tool's own shell when the literal pattern appears anywhere in
  the same command line (the call dies with exit code 144 and takes the rest of the command with it). Write the
  pattern with a bracket (`pgrep -af "chain[3].sh"`), list first, then `kill PID` in a separate call.
- A bare foreground `sleep N` is rejected; wait with `until <condition>; do sleep 20; done`.
- A foreground command is moved to the background at about 10 minutes and killed 10 minutes later. For longer waits
  start the job with `nohup setsid ... &` (it survives) and poll its log with short blocking loops.
- A `( sleep N; stop-command ) &` time-limit guard cannot be cancelled by killing the `sleep`: that makes the
  stop-command run at once. Kill the subshell first, then the sleep.
- Wait-loop conditions should match a precise marker (a `.complete` file, an exact log prefix); loose greps such as
  `failed` matched benign log lines.

**How to apply:** use these patterns from the start in any session that has to supervise long jobs from this shell.
