---
name: terminal-rl-pool-sandbox-facts
description: Measured facts about the sandbox broker / Harbor setup on the terminal-RL pool box (/app/pool) that are not written down anywhere else
metadata:
  node_type: memory
  type: reference
  originSessionId: 84d6e484-9112-49e3-8de7-8e31f74a77fb
  modified: 2026-11-10T19:17:20.723Z
---

Facts measured on 2026-11-10 while auditing `/app/pool` (79 Harbor terminal tasks, GRPO pool). Re-verify before relying on them; the box may change.

- Sandbox broker (`sandbox` CLI, `/etc/sandbox-broker/policy.toml`): max 32 concurrent sandboxes and creates above that are **rejected** (`error [quota]`), not queued; budget 400,000 sandbox-seconds per session; build contexts are hash-allowlisted (`build-contexts.txt`), so any edit under `<task>/environment/` makes that task unstartable on this box. Workaround used: start the original image and apply the Dockerfile delta as shell commands (`/app/audit/deltas/<task>.sh`, wrappers in `/app/audit/pylib/audit_agents.py`, `/app/audit/scripts/mkvariant.sh`).
- `sandbox run` CLI gives the command an open stdin pipe; **Harbor's verifier/agent exec gets stdin=/dev/null**. Do not infer verifier behaviour from `sandbox run` probes (I made that mistake once and had to retract it).
- Sandboxes are gVisor (hostname `modal`, kernel 4.19.0-gvisor), root, no network, no_new_privs; bounding set lacks cap_net_raw/cap_net_admin/cap_sys_admin (file caps with +e make a binary un-exec'able); no mount/losetup/sysctl -w; image ENTRYPOINT is honoured; `nproc`=1 but `nproc --all`/cpuinfo=2; `df /` shows 0% used.
- The platform injects env vars into every process: `SOURCE_DATE_EPOCH=1641013200` (shadow-utils stamps lastchg 2022-01-01), `PYTHONPATH=/pkg/:/root/`, `PYTHONHASHSEED=0`, `TERM=xterm`.
- The sandbox keep-alive process is `sleep infinity` (PIDs 1-3: dumb-init, sh, sleep). `pkill sleep`/`killall sleep` inside a sandbox ends it: next exec fails with `BackendFailure: exec failed` and the episode has no reward (reproduced). Never kill `sleep` by name in tests/solutions.
- The platform runs the container as `/bin/dumb-init -- <image ENTRYPOINT> sh -c "sleep infinity"` (seen with env_609339's `/start.sh`), so an ENTRYPOINT wrapper can replace the keep-alive; this cannot be tried on the box itself (needs a rebuilt image). PID 1's command line therefore contains `sleep infinity` (`pgrep -f sleep` and `ps | grep sleep` list it first); `kill 1` is forwarded to the keep-alive and `kill -9 1` from inside really kills PID 1 - both end the sandbox. SIGSTOP on the keep-alive `sh` (PID 2) keeps a sandbox alive even if its `sleep` is killed, and `sandbox terminate` still works.
- Memory limit is 2048 MB per sandbox. A process exceeding it is **not** OOM-killed: usage sits at the limit ~2-3 min, then the whole sandbox dies (`exec failed`), also when this happens inside the verifier (no reward). `ulimit -v` (RLIMIT_AS) is enforced and gives a normal MemoryError; `ulimit -d` is not enforced. Root-fs writes do not count against memory, `/dev/shm` does.
- Terminus-2's `trajectory.json` usually lacks the step that ended a sandbox/session (seen in 5 of 8 lost sandboxes), so do not conclude the cause from the last recorded step. `LoggingDeltaTerminus2` in `/app/audit/pylib/audit_agents.py` logs keystrokes before sending (validation only).
- Terminus-2 dies with `RuntimeError ... no server running` when the agent's shell in tmux exits (`exit`, `exec cmd`, Ctrl-D, `rm -rf /tmp/*`, `tmux kill-server`); such episodes carry no reward. `VerifierTimeoutError` likewise yields no reward.
- Policy server: `/app/policy/serve.sh` (SGLang, port 30000, model name `policy`); dry-pass settings reproduce with `-a terminus-2 -m openai/policy --ak api_base=http://127.0.0.1:30000/v1 --ak max_turns=30 --ak temperature=1.0` plus model_info 40960/8192, `OPENAI_API_KEY=dummy`. A full 79x8 pass takes ~60 min at 28 concurrent and ~110k sandbox-seconds.
