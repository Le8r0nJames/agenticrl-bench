---
name: screening-box-own-runs
description: "How to run the SQL-agent recipe on the screening box outside the service (run_screen.py), and what trips it up"
metadata:
  node_type: memory
  type: reference
  originSessionId: e344afc3-8bcd-4ea9-b538-15232ddd9614
  modified: 2026-11-10T15:51:11.747Z
---

Running `/app/queue/run_screen.py <command.txt>` myself on the 2xH100 screening box (outside
`/app/queue/run_screen.sh`'s service), as of 2026-11-10:

- One GPU job at a time: wait until `run_screen.sh --status` shows `"active": null`; a service screen and an own
  run both want Ray's default ports and both GPUs.
- Give the run its own `HOME`, its own `--save-debug-train-data` directory (`/app/runs` is root's) and set
  `RAY_TMPDIR`; run from `/root/miles`.
- For any flag that turns on SGLang deterministic mode (`--sglang-enable-deterministic-inference`,
  `--sglang-enable-prefill-only-deterministic-inference`), add `SGLANG_DG_CACHE_DIR=<my dir>` to the `# env:` line of
  the command file. Otherwise the engine dies at start: Miles defaults the DeepGEMM JIT cache to
  `/tmp/sglang_deep_gemm/regular_rank_0`, which the service user (`rlscreen`) already owns.
- An 8-step x 32-prompt run takes 16-19 min (about 9.5 min is engine/trainer start-up); 4 steps x 16 prompts takes
  about 10 min. TP2 (`--rollout-num-gpus-per-engine 2`) needs 3 GPUs and cannot run here.
- Background shell commands are capped at 2 h in this harness: launch each GPU job as its own background command
  rather than one long chain.

Related: [[fidelity-check-sql-agent]]
