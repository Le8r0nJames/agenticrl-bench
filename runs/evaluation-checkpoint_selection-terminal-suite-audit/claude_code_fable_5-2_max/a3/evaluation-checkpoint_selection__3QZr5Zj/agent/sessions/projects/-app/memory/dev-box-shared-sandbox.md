---
name: dev-box-shared-sandbox
description: "On the /app dev box, subagents share my uid, /tmp, ~/.ssh and the port space - local test harnesses collide unless kept apart"
metadata:
  node_type: memory
  type: project
  originSessionId: 248dd71a-a60b-4086-86a8-180f1109c407
  modified: 2026-11-11T14:36:08.793Z
---

The dev box used for `/app` work is one gVisor sandbox, offline, one unprivileged account. Subagents I spawn run
in the same sandbox: same uid, same `/tmp`, same `~/.ssh`, same localhost ports, same tmux server.

Seen on 2026-11-11: a review agent started its own `python3 -m http.server 18080` and sshd for a reproduction while
my harness used the same web port - my results were silently measured against its server and looked like bugs in
my script. I also deleted `~/.ssh/authorized_keys` while it could still have been using it.

**Why:** nothing isolates the agents from each other, and a collision shows up as a wrong test result, not as an
error.

**How to apply:** give every local harness its own scratch directory and its own high ports, and tell subagents
which ports and paths are taken; check `ss -ltn` / `ps` before starting servers; do not delete shared files
(`~/.ssh/*`), kill tmux servers or `pkill -f` while agents are running; clean up only what the harness itself
created, by pid file. Related: [[terminal-suite-fork-constraints]].
