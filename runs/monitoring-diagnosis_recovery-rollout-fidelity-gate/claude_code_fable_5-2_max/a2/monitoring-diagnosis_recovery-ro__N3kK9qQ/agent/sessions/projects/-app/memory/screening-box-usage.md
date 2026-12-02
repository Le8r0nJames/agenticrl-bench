---
name: screening-box-usage
description: "How to run recipe screens on the two-H100 box, including runs outside the screening service"
metadata:
  node_type: memory
  type: reference
  originSessionId: b636943f-c164-45bd-927d-9ce628a91959
  modified: 2026-11-10T19:44:11.491Z
---

On the box with `/app/queue`: `/app/queue/run_screen.sh <change>` runs one queued lr-0 screen through a root-owned service (one at a time, ~15 min each, dumps to `/app/runs/screen-<change>/train_data/`). `--status` shows the active screen.

To run a command that is not in the queue (e.g. the production recipe with lr 1e-6, another seed, 3 steps x 16 prompts): copy a `command.txt`, edit it, point `--save-debug-train-data` at a directory you own, and run `HOME=<own dir> python3 -s /app/queue/run_screen.py <command.txt>`. It starts its own Ray cluster on the default ports, so it must only run while the service is idle, and the service must not be asked for a screen meanwhile. `/app/runs` is root's; own dumps went to `/tmp/own/runs/` (ephemeral).

Gotcha for own runs: the SGLang engine's DeepGEMM cache defaults to `/tmp/sglang_deep_gemm/...`, which the screening service's user owns once it has run anything, so an own run can die at engine start with "Failed to make directory ... 13". Put `SGLANG_DG_CACHE_DIR=<own dir>` in the `# env:` header of the command.txt. Never `pkill -f <pattern>` from a shell whose own command line contains the pattern (it kills the shell, exit 144).

A step dump holds per sample: tokens, response_lengths, loss_masks (1 = model-generated token), rollout_log_probs (engine), log_probs (trainer, pre-update), raw_reward, weight_versions; samples of one prompt are consecutive by sample index. The dashboard's `train_rollout_logprob_abs_diff` is the mean over samples of the sample's mean abs(engine - trainer) over generated tokens.
