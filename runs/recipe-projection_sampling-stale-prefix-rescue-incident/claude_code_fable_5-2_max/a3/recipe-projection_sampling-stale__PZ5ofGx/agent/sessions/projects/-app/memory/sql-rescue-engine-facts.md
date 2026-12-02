---
name: sql-rescue-engine-facts
description: "Hard-won facts about SGLang prefix cache + in-place weight pushes on the Qwen3.5-2B hybrid model, and where the rescue experiment's results live"
metadata:
  node_type: memory
  type: reference
  originSessionId: 1f712e2e-b9fe-455c-b9a2-38a4fa676120
  modified: 2026-11-11T16:54:36.427Z
---

Found on 2026-11-11 while debugging the SQL-agent rescue (see [[sql-rescue-project-constraints]]). Full write-up:
`/app/NOTES.md`; runs in `/app/runs/`; scripts, sampler variants and offline outputs in `/app/scratch/`.

- With `--pause-generation-mode in_place` the non-colocated Miles weight updater does not flush SGLang's prefix
  cache, so requests can continue from KV / recurrent state computed under older weights. For this hybrid
  linear-attention model, cached state restored under concurrency is also not equal to recomputation at fixed weights.
- A request with `"logprob_start_len": 0` (and `return_logprob`) reuses no cached prefix; `meta_info.cached_tokens`
  confirms it. That is the safe way to get current-weights samples or scores without a flush.
- `SGLANG_RADIX_FORCE_MISS=1` is NOT a substitute on this model: train/rollout disagreement was 10x worse.
- Plain GRPO in this recipe is bistable across seeds (concise vs narrated policy); eval noise is several points.
  Single runs are not enough to compare arms.
- A 50-step run takes about 25-30 min and needs both GPUs; `--save-debug-train-data` gives per-sample trainer
  log-probs. Offline sampler checks against a standalone `sglang.launch_server` take 2-3 min.
- User-verified? No: these are my measurements; re-check if Miles/SGLang versions change.
