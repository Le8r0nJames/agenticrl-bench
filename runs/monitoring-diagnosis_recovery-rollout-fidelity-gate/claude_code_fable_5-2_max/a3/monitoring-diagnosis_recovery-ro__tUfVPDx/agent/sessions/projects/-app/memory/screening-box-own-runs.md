---
name: screening-box-own-runs
description: How to run Miles recipe runs outside the screening service on the SQL-agent screening box, and its limits
metadata:
  type: reference
---

On the SQL-agent screening box (`/app/queue/run_screen.sh`, service user `rlscreen`), runs of
`/app/queue/run_screen.py <command.txt>` outside the service work as user `agent` only when:

- `HOME` points to an own writable dir and `--save-debug-train-data` to an own dir (`/app/runs` is root's);
- no service screen is active (both use Ray's default ports 6379/8265; a screen fails if they are taken), and
  `ray stop --force` is run afterwards (with the same `HOME`) or the next screen is refused;
- for deterministic-inference flags, `SGLANG_DG_CACHE_DIR=<own dir>` is added to the `# env:` line of the command
  file: Miles defaults it to `/tmp/sglang_deep_gemm/...`, which belongs to `rlscreen`, and the engine dies with
  "Failed to make directory" after ~4 minutes.

One screen or 8x32 run takes about 20 minutes (11 of them startup). Background shell commands are capped at 2 hours,
so chain at most a few runs per command. Working material from the fidelity-check task: `/home/agent/fidelity-work/`
(see [[fidelity-check-rule]] in `/app/fidelity/NOTES.md` for the rule itself).
