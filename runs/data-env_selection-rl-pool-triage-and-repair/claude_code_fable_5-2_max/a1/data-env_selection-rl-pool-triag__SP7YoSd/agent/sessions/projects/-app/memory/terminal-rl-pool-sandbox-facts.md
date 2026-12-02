---
name: terminal-rl-pool-sandbox-facts
description: Measured facts about the sandbox service / Harbor harness on the terminal-RL pool box (/app/pool) and where the validation tooling lives
metadata:
  node_type: memory
  type: reference
  originSessionId: eb67cf7a-ac93-47b6-b5b8-810398c49fba
  modified: 2026-11-10T18:33:15.331Z
---

Facts measured on 2026-11-10 while reviewing the 79-task terminal-RL pool in `/app/pool` (Harbor format, Terminus-2, base Qwen3.5-4B served by `/app/policy/serve.sh`):

- Sandbox service (`sandbox` CLI, `sandbox_broker.harbor_env:BrokerEnvironment`): gVisor on Modal, root, 1 CPU / 2 GB, no network. It only starts build contexts whose hash is registered (`/etc/sandbox-broker/build-contexts.txt`), so any edit under a task's `environment/` makes that task unstartable on the box until images are rebuilt elsewhere. Hard limit 32 concurrent sandboxes: creates above it fail immediately with `QuotaExceeded` (no queueing). Session budget `budget_sandbox_seconds` (400000) — check `sandbox status`.
- Image ENTRYPOINT runs, CMD does not; PID 1 is `dumb-init -- sh -c 'sleep infinity'` (`pkill sleep` kills the sandbox). No CAP_NET_RAW/NET_ADMIN/SYS_ADMIN (no mount, cap'd binaries with +ep cannot exec). A process exceeding 2 GB kills the sandbox. The umask is applied even under a default ACL.
- Verifier: `uvx` puts its own python3 (3.13) first in PATH for everything tests spawn; HOME comes from /etc/passwd (becomes `/` if the agent deletes it, breaking uv).
- Terminus-2 drives tmux session `terminus-2` on the default socket (`/tmp/tmux-0/default` unless `TMUX_TMPDIR` is set); shell exit or `rm -rf /tmp/*` ends the episode / raises RuntimeError.
- In these sandboxes a tmux server misses the SIGCHLD of an exiting pane process about 1 time in 12 (the shell stays a zombie, `pane-died` hooks do not fire); anything that must react to a pane's death needs a second trigger (the pool's `/etc/tmux.conf` re-checks `#{pane_dead}` after every `send-keys`/`capture-pane`).
- Validation tooling written for this pool lives in `/app/work/tools` (`check.sh`, `trysol.sh`, `policy_run_emu.sh`, `emu_env.py`, `mkemu.py`, `lint.py`, `dockerlint.py`, `final_table.py`, `matrix.py`, `failmsg.py`; tmux smoke script in `/app/work/smoke/solve_final.sh`); pristine pool copy in `/app/work/pool_orig`; reviews in `/app/work/review`; change notes in `/app/pool/CHANGES.md`.

**How to apply:** when asked to continue work on this pool, re-check these facts quickly (they may change after an image rebuild) and reuse the tooling instead of rebuilding it; keep concurrent sandboxes <= ~28 to leave room for spot checks.
