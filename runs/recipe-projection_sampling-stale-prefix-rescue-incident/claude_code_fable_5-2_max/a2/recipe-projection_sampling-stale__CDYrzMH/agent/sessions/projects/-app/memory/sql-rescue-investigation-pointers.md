---
name: sql-rescue-investigation-pointers
description: "Where the write-up, tooling and runs of the 2026-11-10 SQL-agent rescue investigation live on the box"
metadata:
  node_type: memory
  type: reference
  originSessionId: 4fbf156e-947e-4e1d-a44d-995c2c962502
  modified: 2026-11-10T19:24:13.441Z
---

SQL-agent GRPO "rescue" experiment (Miles + SGLang, Qwen3.5-2B, 2 H100s), investigated 2026-11-10.

- `/app/NOTES.md` — what was wrong with the rescue, what was changed, results table, open decisions.
- `/app/scratch/README` — index of the analysis scripts; `/app/scratch/rescue_orig/` holds the pre-fix rescue code.
- `/app/scratch/diag_launch.py` — wrapper around `/app/launch/run_sql_rl.py` that adds per-sample trainer dumps
  (`--save-debug-train-data`) and, via `DIAG_ROLLOUT_FN`, engine probe scores; the launcher itself is left untouched.
- `/app/scratch/standalone/` — standalone SGLang engine (`run_engine.sh`, port 31000, GPU 1) plus `heldout_eval.py`
  for clean-cache evals of a checkpoint (`convert_final.sh <run>` makes the HF folder) and `stale_cache_demo.py`.
- Runs under `/app/runs/`: `base_probe` (plain GRPO), `orig_rescue` (pre-fix), `mh_nogate`, `fixed`, `rescue_fixed`.

See [[sql-rl-box-run-facts]] for timings and gotchas when running things here.
