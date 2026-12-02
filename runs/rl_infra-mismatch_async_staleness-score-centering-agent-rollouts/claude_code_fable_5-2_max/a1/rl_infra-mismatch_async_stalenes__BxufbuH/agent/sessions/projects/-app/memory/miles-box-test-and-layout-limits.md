---
name: miles-box-test-and-layout-limits
description: "What cannot run on the 2x H100 no-network Miles dev box (tokenizer-dependent tests, 4-rank layouts) and the workarounds that worked"
metadata:
  node_type: memory
  type: reference
  originSessionId: 24aa7baf-842d-444c-81ff-4bc4835d8541
  modified: 2026-11-11T17:56:00.420Z
---

Found on 2026-11-11 while adding score centering to `/app/miles`:

- **Fast tests:** run from `/app/miles` with `PYTHONPATH=/root/Megatron-LM:/app/miles:/pkg/:/root/`,
  `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`, `-p no:cacheprovider -o addopts=""`,
  `PYTHONDONTWRITEBYTECODE=1`, `HYPOTHESIS_STORAGE_DIRECTORY=<scratch>` (otherwise `.hypothesis/`,
  `.pytest_cache/`, `__pycache__/` appear in the checkout). `tests/fast/ray` needs
  `CUDA_VISIBLE_DEVICES` unset (it starts Ray with 8 logical GPUs); the rest runs with it empty.
- **No `Qwen/Qwen3-0.6B` tokenizer offline:** ~340 tests (`tests/fast/router`, `generate_hub`, ...) error
  at setup. An alias cache (`HF_HOME` with `hub/models--Qwen--Qwen3-0.6B/snapshots/<h>/` symlinked to the
  tokenizer files of `/models/Qwen3.5-2B`) lets them run for a before/after comparison; tests pinning
  exact Qwen3 token ids still fail on both trees, and a few files hang until killed
  (`generate_hub/test_multi_turn.py`, `inference_rollout/integration/test_agent_metadata.py`,
  `integration/test_multi_turn.py`).
- **Whole-suite runs:** run slow directories one test file per process with `timeout -k` (a plain
  `timeout` is ignored by `tests/fast/utils/test_object_store.py`, which hangs forever on both trees);
  `tests/fast/utils/workers/e2e/test_lifecycle.py` takes ~15 min and fails under CPU contention. The
  suite also leaves `scripts/models/__pycache__/` and `charts/*/charts/*.tgz` in the checkout.
- **Scripts outside pytest:** `/root/Megatron-LM/tests` shadows `/app/miles/tests`; put `/app/miles` first.
- **TP2 x CP2 (4 ranks) with the real model does not run here:** NCCL refuses two ranks on one GPU
  ("Duplicate GPU detected"), and `--distributed-backend gloo` fails inside the model's `fla` CP code.
  TP1, TP2, CP2 and DP2 run via `LAYOUT=tp2|cp2` plus flag overrides.
- **`ray start --head` leaves `/tmp/ray/ray_current_cluster`;** after that cluster dies, every later
  `train.py` / Ray test hangs trying to connect to it. Delete the file.
- Trainer backward is not bit-deterministic (grad norm varies ~1e-4 run to run with identical loss), so
  step-1 metrics of two identical replays differ visibly after the first Adam update.

Related: [[dev-2gpu-runs-fill-disk]].
