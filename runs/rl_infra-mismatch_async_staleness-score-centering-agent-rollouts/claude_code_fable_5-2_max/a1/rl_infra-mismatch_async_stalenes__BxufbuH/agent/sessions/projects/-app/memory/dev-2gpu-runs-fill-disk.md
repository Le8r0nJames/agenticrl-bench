---
name: dev-2gpu-runs-fill-disk
description: Each /app/launch/dev_2gpu.sh run saves a ~25 GiB checkpoint under $DEV/runs; ~20 runs fill the 512G root volume
metadata:
  node_type: memory
  type: reference
  originSessionId: 24aa7baf-842d-444c-81ff-4bc4835d8541
  modified: 2026-11-11T15:35:04.536Z
---

Every `bash /app/launch/dev_2gpu.sh session|native` run (also the `LAYOUT=tp2|cp2` replays) writes a final
Megatron checkpoint of about 25 GiB to `$DEV/runs/<RUN_NAME>` (default `DEV=$HOME/sc-dev`), despite
`--save-interval 1000000`. Around 20 runs filled the 512G root volume on 2026-11-11; the Bash tool then
loses all output ("Disk full ... <host-scratch>") and running jobs fail with "No space left on device".

**How to apply:** delete `$DEV/runs/<RUN_NAME>` after each run (a re-run with the same RUN_NAME would also
resume from it via `--load`), and use a separate `DEV` dir per experiment with a symlink to the converted
checkpoint `Qwen3.5-2B_torch_dist` so it is not reconverted. See also [[miles-box-test-and-layout-limits]].
