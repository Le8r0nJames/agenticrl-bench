# Public-review status — not a released task

## Latest target-stack evidence (2026-12-08)

An isolated public-package candidate now uses Torch 2.9.1+cu129, MCore 0.19.0,
SGLang 0.5.10.post1, AWEX 0.9.0, mbridge 0.15.1 and source-built TE 2.14.0.
On a two-device AIS allocation advertised as B300 (device-reported name L20D,
compute capability 10.3), both ranks passed TE BF16 linear forward/backward,
NCCL all-reduce, and imports of the Qwen3.5 bridge and AWEX/SGLang adapter.
MCore's gradient norm/scaling functions selected TE rather than local fallbacks.
These are operator/import checks, not model training or performance acceptance.

The first complete-training smoke failed before model initialization because
the experimental entry called HF Dataset.select on a lazy RDataset. The new
train_colocated.py passes the requested split to the loader and never calls
select or len on an unconnected remote proxy. Regression tests and a real CPU
RDataset/GSM8K split check passed. Clean comparison sources are staged; complete GRPO,
AWEX transfer, visual execution and performance calibration remain unverified.
No success or speed threshold is inferred from the failed smoke.

The public Qwen/Qwen3.5-0.8B snapshot at
2fc06364715b967f1860aea9cf38778875588b17 was downloaded and verified against
Git/LFS identities for the smoke. This does not finalize both scenario recipes.
The previous shared model directory was incomplete and was not used.

## Current task: repair V2 to pass the V1 migration gate

**Fixed-source compatibility blocker:** a colocated scheduling strategy alone
does not select the colocated AWEX transfer protocol on either frozen SHA.
The trainer calls actor.connect_engine; in the AWEX branch of
areal/v2/training_service/controller/controller.py the call to ctrl.connect
omits colocate. WeightUpdateController.connect defaults it to False, and the
gateway selects its colocated metadata/init/transfer path only when it is True.
The low-level colocated integration test sets the flag explicitly; it does not
exercise the trainer call site. The two fixed versions have identical training
controller source. Neither a successful configuration parse nor a colocated Ray
allocation proves that the right transfer path ran.

Both comparison arms now use the same public colocation integration
(`eee15b8e3d24e4a76c84b08ce1b58611b1bab934`). From the task root, run
`bash solution/stage_calibration_arms.sh LOCAL_AREAL_REPOSITORY NEW_DIRECTORY`
with that object present. Use the `slow` export for both V1 and initial V2;
use `reference` for repaired V2. The script checks each exported Git tree
against its fixed identity before writing READY. This is source attestation,
not evidence that a live versioned transfer or subsequent rollout succeeded.

The task now covers text and visual complete GRPO scenarios, not only a transport
microbenchmark. Use the repository's existing Harbor runner for the coding agent.
tests/MIGRATION-ACCEPTANCE.md defines the experiment and grading plan;
environment/migration-experiments.json records proposed models and a bounded,
proposed smoke-test budget. Offline smoke recipes and pins exist for both
scenarios. The reference script applies the historical patch; its performance
has not been accepted on the expanded task. No threshold has been set.

The built-in run/run.sh --agent codex --attempts 1 --concurrent 1 --print-config
was exercised successfully with Harbor 0.23.0, without submitting a job.
It adds installer host allowlists including GitHub. Validate actual build versus
agent-phase network access before claiming offline isolation. Configuration
generation is not platform/GPU acceptance. The task directory name is retained
for continuity, although its original GSM8K-only name is now narrower than scope.

## Binding scope correction

The task requires **V2 colocation + Megatron + SGLang + AWEX + complete GRPO
training cycles**, including real updates and subsequent rollouts. Two B300 GPUs
are a resource target, not authorization to substitute FSDP or separation.
Existing FSDP separation/eval recipes and ABBA measurements are auxiliary
diagnostics, NOT target-task calibration or acceptance. Raw records are preserved.
Their sample counts, concurrency and timing do not define the training workload.
No task performance threshold may be derived from those runs.

The previous candidate eval entry point is disabled. The colocated smoke launcher
exists; successful GPU execution, dependency acceptance, and a frozen measured
workload are still required before calibration. See `environment/experiment-contract.json`.
CPU contract checks do not prove that the requested GPU topology runs.

The recipe generator now requires an explicit SHA256-pinned resolved recipe,
with no automatic workload defaults. CPU cycle-record checks cover declared
physical colocation, ordered full-cycle phases, weight-version progression and
memory handoffs. Bundle verification cross-checks cycle and optimizer receipts,
but they are not yet wired to trusted live observations. Historical build/ABBA/training launch paths are disabled to
prevent accidentally presenting auxiliary runs as target-task validation.

## Auxiliary implementation and historical status

The target is two B300 GPUs; H100 has not been tested. Fixed PR #2055 base/head,
public model/data revisions, dependency hashes and the reference diff are included.
Do not interpret the proposed eight-hour agent budget as completed acceptance.

Implemented: public build recipes, fixed workload/config generation, sequential
ABBA driver, exact export coverage checks, independent CPU reward computation,
parameter/optimizer transition checks, source freezing, protected-file collection,
evidence sealing and composed evidence checks. CPU fixtures exercise reduced
work, replay, tampering, incorrect rewards and skipped updates. These are not live
GPU negative-control trials.

One full base rollout has complete sample coverage with matching backend token
counters. It used an internal container with public dependencies and a common
server keepalive adaptation; it is not pristine public-image calibration. The
head comparison hit its allocation-time limit after 8536 of 10552 measured
samples; it is invalid for timing comparison. Repeated calibration remains
unaccepted. No performance threshold
is published. A separate short base training smoke completed three updates;
trusted optimizer observation and head training acceptance remain pending.

Release blockers:

- Build and run the public candidate and verifier images on target hardware.
- Implement the protected GPU observation service and private per-trial key
  provisioning; do not sign candidate-written logs as if they were observations.
- Verify process isolation/quiescence and wire Harbor collection to that service.
- Measure repeated complete base/head workloads; calibrate a stable threshold.
- Run the real base, reference and work-reduction candidates through Harbor.

`tests/test.sh` deliberately reports infrastructure-not-ready with reward zero.
It cannot be enabled by candidate flags or fabricated report files. Maintainer
experiment records are excluded from the public-review export; originals remain
in their original locations. The export is suitable for review, not a claim that
the benchmark PR is ready to merge.
