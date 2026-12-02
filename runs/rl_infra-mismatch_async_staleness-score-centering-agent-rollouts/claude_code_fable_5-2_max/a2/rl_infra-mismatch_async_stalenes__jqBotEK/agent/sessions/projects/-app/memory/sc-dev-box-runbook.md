---
name: sc-dev-box-runbook
description: "How to run and verify the Miles SQL-agent recipes on the 2xH100 dev box (timings, pitfalls, tricks that are not in the repo)"
metadata:
  node_type: memory
  type: reference
  originSessionId: d853b14a-1681-4dc4-a0c2-41de6555cc52
  modified: 2026-11-11T19:10:05.238Z
---

Environment facts for `/app/miles` + `/app/launch/dev_2gpu.sh` on the 2x H100 box (no network), learned 2026-11-11 while adding score centering ([[score-centering-acceptance-criteria]]).

**Running the recipes**
- **Disk: every `dev_2gpu.sh` run ends by saving a ~25 GiB checkpoint to `$DEV/runs/$RUN_NAME`** (`--save-interval` does not prevent the final save). The root volume is 512 GB and also holds `/app`, `/logs` and `/tmp`; ~18 scratch runs filled it, which hung a test suite, failed runs at save time and made the Bash tool lose all command output. Delete `$DEV/runs/$RUN_NAME` after each scratch run. If the disk is already full, redirect output to `/dev/shm` (separate 2 TB tmpfs) and read it from there.
- A `dev_2gpu.sh session|native` run takes ~6-7 min (engine boot ~3 min). Checkpoint conversion ~1 min on first use; reuse it across `DEV` dirs by symlinking `Qwen3.5-2B_torch_dist`.
- `--load` points at `$DEV/runs/$RUN_NAME`: reusing a `RUN_NAME` resumes from the saved checkpoint instead of the base weights.
- Train-only replay at TP1: `dev_2gpu.sh <recipe> --load-debug-rollout-data <tmpl>` (plus `--save-debug-rollout-data <scratch>` or the loaded file is rewritten in place). `LAYOUT=tp2|cp2` replays on both GPUs; appending `--tensor-model-parallel-size 1` to `LAYOUT=tp2` gives DP2.
- Peak trainer memory: `--custom-megatron-before-train-step-hook-path <module.fn>` can reset `torch.cuda` peak stats and wrap `optimizer.step` to print them. The first optimizer step allocates ~15 GiB of Adam state, so step 1 peaks ~15 GiB above step 0 for every loss.

**Numerics to expect (not bugs)**
- A run that JIT-compiles a TileLang kernel (first run of a new layout/shape; `grep "TileLang begins to compile"`) gives slightly different numbers than later warm-cache runs. Compare only warm runs.
- TP1 replays are bit-reproducible. At CP2 the forward is reproducible but the grad norm varies ~2e-4 run to run (PPO too).
- The same rollout gives a score-centering loss within ~1-4% and grad norms within ~0.4-3.5% across TP1/TP2/CP2/DP2 (bf16 forward differences; PPO's log-prob metrics and grad norm move the same way, only PPO's loss value hides it because its ratio is ~1). MIS weights amplify it: at T=0.7 the native recipe's grad norm moved -6.8% from TP1 to CP2, where PPO moved +2.0% and `--score-centering-is none` +0.3% on the same rollout. Given identical logits the loss is layout-exact (4-rank gloo check).
- Adam's first step moves every weight by ~lr regardless of gradient size, so step 1 of a 2-step replay differs between runs/layouts by ~0.5% in loss even when step 0 agrees to 1e-4.
- Independent check of a trainer loss: `AutoModelForCausalLM.from_pretrained("/models/Qwen3.5-2B", dtype=bfloat16)` loads offline; its logits agree with Megatron's to ~1-4% in the loss.

**More ranks than GPUs is not possible for the real trainer**
- 4 trainer ranks (TP2 x CP2) cannot share the 2 GPUs: CUDA rejects `CUDA_VISIBLE_DEVICES=0,1,0,1`, NCCL rejects two ranks of one communicator on a device ("Duplicate GPU detected"), and `--distributed-backend gloo` fails inside the model's CP communication (`fla/ops/cp/comm.py`). Check that layout at the loss level with 4 gloo processes (pattern: `tests/fast/dist_utils.run_multiprocess`).
- Never `ray start --head` in the default temp dir while anything else runs: `/tmp/ray/ray_current_cluster` makes every other `ray.init()` on the box (test suites, plain dev runs) attach to that head, and wait forever once it is gone. Use `--temp-dir`, or delete the file.

**Test suite**
- Most session/router tests need hub tokenizers (`Qwen/Qwen3-0.6B`, `Qwen/Qwen3-4B`); offline they error. `HF_HUB_OFFLINE=1` makes them fail fast instead of waiting for retries (the suite is otherwise hours). A stand-in cache (`HF_HOME` with `models--Qwen--Qwen3-0.6B/snapshots/<rev>/` filled from `/models/Qwen3.5-2B` tokenizer files plus a qwen3 `config.json`) lets about two thirds of them run; compare pristine vs modified outcomes, not absolute results.
- `tests/fast/utils/test_object_store.py::TestMooncakeObjectStore` hangs forever here: deselect it. Use `--continue-on-collection-errors`. `test_loss_snapshot.py` fails on the pristine tree too (needs `git clone`).
- Do not run the same test group of two trees concurrently (the worker e2e tests collide); the `ray_local_mode` fixture fails if `CUDA_VISIBLE_DEVICES=""`. `pytest-timeout`, `pytest-xdist`, `ruff`, `pyflakes` are not installed; `black`/`isort` are (line length 119). Some tests hold ~10 GiB on GPU 0.

**Shell pitfalls of the Bash tool**
- `pkill -f PATTERN` / `ps | grep PATTERN | kill` match the tool's own shell whenever the literal text appears anywhere in the command (heredocs and later commands included); the `[p]attern` trick only helps if the plain text appears nowhere else. Kill by PID or from a script file.
- Foreground `sleep` is blocked: wait with `until` loops (max 10 min per call) or background jobs.
