---
name: sql-rl-box-run-facts
description: "Practical facts for running the SQL-agent RL recipe on this 2xH100 box (timings, GPU contention, eval noise, shell gotcha)"
metadata:
  node_type: memory
  type: project
  originSessionId: 4fbf156e-947e-4e1d-a44d-995c2c962502
  modified: 2026-11-10T19:24:20.439Z
---

Facts measured on 2026-11-10 while running `/app/launch/run_sql_rl.py` (see [[sql-rescue-investigation-pointers]]):

- A 50-step run takes about 55-60 min (startup ~4 min, ~35-50 s/step, each eval ~75 s). It needs both GPUs
  (trainer ~40-56 GB on GPU 0, engine ~63-72 GB on GPU 1), so runs cannot overlap; a standalone engine also has to
  wait for a gap. The launcher kills any running sglang/ray at start.
- Launcher leftovers: after killing a run, `sglang::scheduler` / `sglang::router` processes can keep GPU 1 allocated;
  kill them by PID before starting anything else.
- In-run held-out evals are noisy (2 samples/prompt) and, because weights are pushed in place and the engine's prefix
  cache is never flushed, they run on prompt KV cached at earlier evals. For comparisons use a clean-engine eval of
  the final checkpoint with 8 samples/prompt.
- Run-to-run spread is large: two statistically identical plain-GRPO runs ended at 37% and 54% hard-set pass@1.
- Shell gotcha: `pkill -f <pattern>` kills the calling shell when the pattern also matches the command line it was
  typed in. Use a bracket in the pattern (`pkill -f "run_sql_r[l]"`) or kill by PID.

**Why:** each of these cost time to find out. **How to apply:** plan GPU work sequentially, budget an hour per
training run, and do not draw conclusions from a single in-run eval curve.
