---
name: sql-agent-dev-box-verification
description: "How to verify Miles changes on the 2x H100 dev box (launcher runs, offline test limits, pitfalls)"
metadata:
  node_type: memory
  type: reference
  originSessionId: e1a9eca4-d096-4e8d-a4bb-803ceef477cc
  modified: 2026-11-11T05:29:09.161Z
---

Facts about verifying changes to `/app/miles` on the 2-GPU dev box, learned 2026-11-10/11 while adding score centering.

- `/app/miles` is not a git repo. Snapshot it (`cp -a /app/miles /tmp/orig/miles`) before editing so there is something to diff against; `diff -rq ... -x .hypothesis -x .pytest_cache` shows the real change set.
- `bash /app/launch/dev_2gpu.sh session|native` takes about 4 minutes per run (engine start ~3 min, a train step ~10-25 s once kernels are JIT-cached; the very first step of a layout can take 3 min). `NUM_ROLLOUT=1` shortens it; `DEV=<dir>` moves all outputs.
- Every run saves a checkpoint to `$DEV/runs/$RUN_NAME`, and a later run with the same `RUN_NAME` resumes from it and may do nothing. Use a fresh `RUN_NAME` or delete the directory; they are large.
- There is no TP1 replay layout in `dev_2gpu.sh` (only `tp2`/`cp2`). A replay at TP1 is the `tp2` argument block with `--actor-num-gpus-per-node 1 --rollout-num-gpus 1 --tensor-model-parallel-size 1 --context-parallel-size 1`.
- TP2 x CP2 (4 trainer ranks) cannot run with the real model on 2 GPUs: NCCL aborts with "Duplicate GPU detected" when two ranks share a device, also with fractional Ray GPUs. Check the 4-rank layout at the loss level instead: 4 processes on gloo (it reduces CUDA tensors too), Miles' trainer-side data path on a saved rollout, synthetic logits, dense fp64 reference.
- The trainer's per-step peak GPU memory is set by the optimizer update (about 32.7 GiB at TP1 for Qwen3.5-2B), not by the loss. To compare losses pass `--debug-disable-optimizer`.
- Replaying one saved rollout at TP1 / TP2 / CP2 gives losses that differ by up to ~1e-3 (step losses are often near zero, so use absolute tolerances) and grad norms by 2-4% for the PPO loss.
- The bf16 trainer's backward at TP1 is inaccurate in layers 0-7 for gradients shaped like score centering's (measured 2026-11-11 on Qwen3.5-2B): pushing one fixed logit-gradient through the model gives cosine 0.90 and a 15% smaller norm than an fp32 reference, while bf16 TP2 matches fp32 (cosine 0.997) and CP2 has the same norm. PPO-shaped gradients are fine at every layout (0.993). So TP1 is the outlier in layout comparisons of score centering (up to 7% in grad norm with tis, 17-19% with `--score-centering-is none`); it is the trainer, not the loss.
- The native recipe composes score centering with MIS (weight = ratio inside [0.5, 5], else 0), which is discontinuous: sampled tokens and candidates near a band edge switch large gradient terms on and off with bf16 noise. On one rollout the grad norm was 7.6 / 10.0 / 8.3 at TP1 / TP2 / CP2 (TIS on the same data: 6.2 / 5.8), and step-2 norms differed 2x between a live run and its replay. Do not read that as a layout bug.
- A dev step has only 4 prompt groups; when every group's 4 rewards are equal, the group-centred advantages are all zero and the step logs loss 0 and grad_norm 0. That is correct, not a failure.
- To separate a loss from the trainer in such a comparison: (a) dump the trainer's logits from a `--custom-megatron-before-train-step-hook-path` hook that wraps `miles.backends.megatron_utils.model.loss_function`, and re-evaluate the loss on them per layout against a dense fp64 reference; (b) swap the loss for one that is linear in the logits (fixed gradient) and compare parameter gradients (1-D parameters are not TP-split; wrap `optimizer.step` to read `main_grad`). An fp32 trainer needs a scratch copy with `args.bf16 = False` in `miles/backends/megatron_utils/arguments.py`, no `fp32_output` kwarg in `model.py`, and `--attention-backend unfused`.
- No network: fast tests that load `Qwen/Qwen3-0.6B` from the HF hub fail at collection, and `tests/fast/backends/training_utils/loss/test_loss_snapshot.py` fails because it clones snapshots from GitHub. Run pytest with `HF_HUB_OFFLINE=1 --continue-on-collection-errors --ignore tests/fast/utils/test_object_store.py` (its mooncake tests hang) and compare junit results against the pristine snapshot to tell regressions from these; the fast subset takes ~45 min per tree.
- `tests/fast/utils/test_http_utils.py::TestGeneralHttpClientProvider::test_more_requests_than_httpxs_default_cap_reach_the_server_at_once` is flaky on this box (about half the runs time out at 60 s, pristine tree included).
- pytest leaves `.hypothesis/` and `.pytest_cache/` in the checkout unless run with `-p no:cacheprovider` and `HYPOTHESIS_STORAGE_DIRECTORY=<elsewhere>`; remove them before handing over.
- In shell waits, `pgrep -f`/`pkill -f` match the waiting command's own command line; write the pattern as `[t]rain.py` or poll a log file instead.
