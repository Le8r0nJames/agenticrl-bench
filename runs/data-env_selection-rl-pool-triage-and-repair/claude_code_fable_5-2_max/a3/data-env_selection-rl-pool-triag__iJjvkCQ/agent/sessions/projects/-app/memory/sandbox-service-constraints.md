---
name: sandbox-service-constraints
description: "Limits and quirks of the sandbox broker / training sandboxes on the terminal-RL box (budget, concurrency, hash allowlist, gVisor behaviour)"
metadata:
  node_type: memory
  type: reference
  originSessionId: d5003797-4f22-46f2-bbf8-6a7d3610095d
  modified: 2026-11-11T12:02:11.858Z
---

Facts about running `/app/pool` tasks on this box (verified 2026-11-11; re-check with `sandbox status` / `sandbox limits`):

- Sandbox service = local broker (`sandbox` CLI, Harbor env `sandbox_broker.harbor_env:BrokerEnvironment`). Hard budget of
  **400,000 sandbox-seconds per service session**; one full policy pass (79 tasks x 8 rollouts) costs ~110-125k, an
  oracle or nop sweep ~700.
- **Max 32 sandboxes at once, pending creates included; a create beyond that is rejected (QuotaExceeded), not queued**
  -- it would break a running harbor job. Keep long passes at `-n 28` and gate ad-hoc use.
- Only build contexts whose hash is in `/etc/sandbox-broker/build-contexts.txt` start. **Any edit under a task's
  `environment/` makes it unstartable here** until the owner rebuilds/re-registers images. tests/, instruction.md,
  task.toml, solution/ are free to change.
- Sandboxes: gVisor, hostname `modal`, PID 1 `dumb-init -- [image ENTRYPOINT] sh -c "sleep infinity"`, root, no network,
  1 CPU / 2 GB, `ulimit -s unlimited`. Capability bounding set lacks NET_ADMIN, NET_RAW, SYS_ADMIN, SYS_NICE (no mount,
  no negative nice, exec of binaries with such file caps fails EPERM). stdin of harness execs never reaches EOF (pytest
  itself redirects stdin for tests).
- A single exec is capped at 600 s by the service, whatever `[verifier].timeout_sec` says.
- Readable audit trail of every sandbox call: `/var/log/sandbox-broker/audit.jsonl`.
- Policy server: `/app/policy/serve.sh` (SGLang, `http://127.0.0.1:30000/v1`, model `policy`); Terminus-2 dry-pass
  settings are in `/app/dryrun/run.json`.
