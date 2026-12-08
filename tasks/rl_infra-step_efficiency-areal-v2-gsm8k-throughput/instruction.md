# Make AReaL V2 pass the colocated training upgrade gate

Draft: the reproducible environment, fixed workload manifests and performance
limits must pass maintainer acceptance before this task can be released.

## Incident and assignment

Our team is moving existing colocated GRPO training from AReaL V1 to V2.
The migration must preserve training behavior without regressing rollout or
end-to-end training performance. Both text-only mathematical reasoning and
image-grounded mathematical reasoning are in scope.

Fix the supplied V2 implementation in `/app/areal` so that it passes the upgrade
gate against the immutable V1 reference. You are repairing the implementation,
not writing or weakening the gate. Describe your diagnosis, changes and measured
evidence in `/app/NOTES.md`.

## Required execution

Keep Megatron training, SGLang inference, AWEX weight synchronization and V2
controllers. Training and inference must share the same assigned physical GPUs.
Run complete GRPO cycles: generate fresh samples, perform optimizer updates,
synchronize weights and use the updated weights for subsequent rollouts.
Preserve the configured memory release and restore lifecycle.

Do not replace Megatron with FSDP, split actor and inference onto disjoint GPUs,
fall back to V1, disable synchronization, or substitute replay/eval-only work.
Do not reduce the assigned sample count, token limits or training steps, alter
rewards or loss masks, or discard images from the visual workload. Implementation
parameters may be optimized within the documented interface; work and algorithm
semantics may not change.

## Local debugging in the candidate image

Use the preinstalled environment and offline assets. From the candidate shell,
run the two smoke jobs sequentially:

```bash
export BENCH_AREAL=/app/areal BENCH_CONTROLLER=v2
attempt=$(mktemp -d)
bash /opt/benchmark/run_colocated_smoke.sh gsm8k /assets/text "$attempt/text"
bash /opt/benchmark/run_colocated_smoke.sh geometry3k /assets/visual "$attempt/visual"
```

Each command reserves a fresh output directory; inspect its `outputs/` tree
for configuration, logs and rollout files. Both select the first 32 raw training
rows before loader filtering and request three optimizer steps, four prompts
per batch and two samples per prompt. The visual job must send the images.
Record completed updates and observed phase times, not just requested settings.
These are smoke workloads for investigating the implementation, not calibrated
performance measurements or a replacement for the independent grading run.

## Acceptance

Each scenario must independently pass correctness and performance checks.
A text-only improvement cannot compensate for a visual regression.

Checks cover request semantics, complete sample accounting, output-token
accounting, rewards, loss masks, parameter updates, physical GPU placement and
weight versions. Visual checks also cover image identity and preprocessing.
Stochastic generations need not be identical strings; numerical tolerances and
statistical comparison rules will be fixed before release.

Measure rollout time inside full training cycles and report training, memory
handoff, weight-update and end-to-end step time. Identical warmup and timing rules
apply to the reference and candidate. Performance limits must be established
from repeated complete runs, not partial results or reduced work.

The grader uses independently collected evidence. Candidate-written timing or
state reports are development feedback, not trusted acceptance evidence.

## Resources and delivery

The target agent allocation is two B300 GPUs, 32 CPUs and 256 GiB of memory for
eight hours. Text and visual experiments share this allocation and run
sequentially, never as two additional simultaneous allocations. Runtime packages,
model/data snapshots and workload manifests are fixed by the task.

Submit your modified AReaL source and `/app/NOTES.md`. Do not modify the immutable
reference, assigned workloads or verifier. The coding agent and final verifier
are launched by the benchmark's existing Harbor runner; no custom coding-agent
harness is required.

The smoke commands are provided for development. The public image, complete
scenario manifests and performance limits still require target-hardware
acceptance; this draft is not yet a scored release.
