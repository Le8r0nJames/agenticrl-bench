---
name: suite-dev-box-and-harbor-facts
description: "What this dev box can run when working on /app/suite, where Harbor's source is, and cluster semantics worth knowing"
metadata:
  node_type: memory
  type: reference
  originSessionId: 9385bdba-cccf-4e34-a526-1b9219c601eb
  modified: 2026-11-11T12:39:04.044Z
---

Facts for working on the terminal suite fork in `/app/suite` (Harbor task format), checked on 2026-11-11:

- Harbor 0.23 source is readable at `/opt/harbor/lib/python3.12/site-packages/harbor` (run its code with
  `/opt/harbor/bin/python`). Useful files: `models/task/config.py` (task.toml schema), `environments/modal.py`,
  `verifier/verifier.py`, `agents/oracle.py`.
- Cluster semantics from that source: `--cpus limit` = Modal request of 0.125 CPU with a hard cap at `cpus`;
  `--memory limit` = hard cap; on a verifier timeout the verifier log is never downloaded (no `verifier/` dir).
- This box is an offline gVisor sandbox: no docker, valgrind, R, coq, expect, rustc or Chrome. It does have gcc/g++
  (ASan/LSan work), node, git, tmux, sqlite3, ssh/ssh-keygen/sshd, uv/uvx, pytest, numpy, pandas (no pyarrow), bs4.
- Tests can usually be dry-run locally by copying `tests/test_outputs.py` to a scratch dir with `/app` paths
  sed-substituted and feeding it the reference output from `solution/solve.sh`.
- Under `uvx ... pytest`, a bare `python` is the throw-away virtualenv's interpreter (verified with local uvx), not
  the image's system Python.

See also [[suite-audit-safeguard-blocks]].
