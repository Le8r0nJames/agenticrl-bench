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

This draft does not yet include accepted scenario manifests, executable GPU
feedback commands or calibrated limits. It is not a runnable scored release.
