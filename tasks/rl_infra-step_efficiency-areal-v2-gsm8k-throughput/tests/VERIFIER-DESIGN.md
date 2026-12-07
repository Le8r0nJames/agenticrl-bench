# Independent verification boundary (components implemented; integration pending)

Acceptance requires V2 Megatron/SGLang colocation with AWEX in a complete GRPO
cycle, not the old FSDP separation eval plus a disconnected training smoke.
The protected observer must establish actor/inference physical GPU overlap,
actual backends, optimizer updates, memory lifecycle and updated weight versions
used by subsequent rollouts. Existing CPU receipt checks do not establish these
deployment facts. Trusted observations and negative controls must reject FSDP
substitution, disjoint GPU placement, skipped synchronization and eval-only runs.
These are release blockers, not implemented GPU checks.

`verify_cycle_receipt.py` now checks normalized full-cycle records on CPU:
exact assigned GPU UUID sets for both roles, backend/version identity, ordered
rollout/handoff/train/weight-update/handoff intervals, optimizer counters,
completed synchronization, next-rollout weight versions and memory lifecycle
observations. CPU negative fixtures exercise substitutions and skipped phases.
It reports provenance unverified and is not yet integrated into the authenticated
bundle schema or live Harbor GPU collection. A candidate can fabricate such
records; only a protected observer can make them suitable for grading.

The current `test.sh` invokes the isolated CPU entrypoint and intentionally fails
closed with a structured infrastructure-not-ready report and zero reward. It
does not use candidate-controlled flags to enable scoring. The offline ABBA report and
agent-run evaluation script are development evidence, not a scored submission.
Do not enable scoring merely because those reports contain passing flags.

Implemented component: `verify_work_receipt.py` validates supervisor-normalized
expected work against backend generation records and exported training tensors.
It checks exact sample identity, prompt tokens, canonical sampling contract,
phase timing, output tokens, prompt/output loss masks and independently scored
rewards. `test_work_receipt.py` exercises reduction, duplication, replay and
fabrication negatives on CPU fixtures. These fixtures are NOT real GPU negative
controls. No authenticated collector/normalizer or training-update observer is
implemented yet; this component explicitly reports provenance and training as
unverified and does not return a performance pass. Its initial contract forbids
retries; future retry support must account for all attempts rather than deduping.

Implemented source-capture component: `freeze_source.py` copies through no-follow
file descriptors, rejects hardlinks and special files, bounds entry count/bytes/
depth, detects in-file mutation, preserves executable identity and returns a tree
hash over captured content. It never imports candidate code. The caller must
protect the destination parent, stop candidate writers and execute the snapshot
unprivileged. This is not an atomic live-tree capture, authenticated receipt or
sandbox. The privileged supervisor and Harbor collection wiring remain pending.

Implemented training-transition checker: `verify_training_receipt.py` requires
three-way consistency between expected batch IDs, optimizer step increments and
parameter/optimizer content-digest chains, plus finite loss and nonzero finite
gradient norm. It is restricted to fresh short training runs, not recover.
It does not generate these observations: a protected observer must inspect the
actual actor state. Hashes written by candidate code are not trusted evidence.

## Reference pattern and necessary differences

Implemented collection CLI: `collect_evidence.py` freezes final candidate source,
checks it against the protected measured-source identity, reads the fixed evidence
file set via no-follow descriptors and seals it. It rejects writable/non-root
evidence and non-private keys. It requires the supervisor to quiesce candidate
processes first; it does not claim to stop escaping descendants itself. Actual
filesystem and UID-65534 permission tests run on CPU. No existing experimental
logs have been relabeled as protected supervisor observations.

`verify_bundle.py` composes authentication, exact workload/runtime assignment,
phase/global sample coverage, independent reward and optimizer-transition checks.
It requires a positive calibrated threshold; no such production threshold is
provided yet. `reward_scorer.py` independently decodes backend IDs with a pinned
tokenizer and uses math-verify 0.8.0 in the fixed base's argument order. Three real
CPU scoring fixtures pass; actual trajectory parity and scorer dependencies in
the final CPU Docker image are not yet accepted. The Harbor entrypoint still
fails closed rather than treating these fixture checks as scored GPU acceptance.

Implemented transport-integrity component: `evidence_seal.py` binds exact file
names, lengths and SHA256 hashes to a per-trial nonce and measured source digest
using HMAC-SHA256. CPU tests reject modified/missing/extra evidence, wrong keys,
cross-trial replay, wrong source and path traversal. This is an in-memory API,
not a deployed collector. The per-trial key must be provisioned privately to
supervisor and verifier, never to the agent/image/collected files. Only independently
observed records may be sealed. Signing untrusted candidate logs does not make
them true. Key provisioning, protected file reads, and Harbor bundle wiring
remain release blockers; no signing secret is included in this task.

The repository's `rl_infra-chat_template-slime-tito-session` task retains a live
run in a root-owned service, records the candidate tree before and after, freezes
the candidate and kept evidence through `verifier.collect`, and checks the
bundle in a separate CPU verifier. Adopt that separation, not its workload or
performance settings. In particular its gateway uses `force_close=True`:
copying that HTTP behavior into this connection-pool task could change the
bottleneck being measured. Any observation proxy requires a new instrumented
base/head calibration; its overhead cannot be assumed negligible.

## Required ownership and data flow

1. A privileged supervisor owns the pinned model, workload, reference runtime,
   benchmark clocks and backend evidence directory. It exposes only a bounded
   start/status API, not arbitrary commands, paths, environment or configuration.
2. Candidate Python always executes as an unprivileged process. Running a
   root-owned script that imports writable `/app/areal` as root is not isolation.
3. The serving backend is independently owned and inaccessible for arbitrary
   model reloads, counter resets or fabricated trace writes. Its request recorder
   binds each actual generation to a workload identity and sampling contract.
   Candidate-authored request IDs alone do not establish identity.
4. The supervisor records source content hashes at both ends and retains raw
   backend requests/results, frontend outputs, phase boundaries and exit status.
   Model/data identities, actual resource limits and dependency identities must
   accompany each receipt. Agent-provided elapsed times are never scored.
5. After candidate processes stop, Harbor collects the final source and the
   protected receipt. The CPU verifier checks the final tree equals the measured
   tree and validates the receipt. Missing, corrupt or untrusted evidence is an
   infrastructure/invalid outcome, not a successful zero-duration optimization.

These boundaries are not supplied by the current Dockerfile. A candidate-owned
Ray cluster plus candidate-written logs does not satisfy them. GPU training
smoke evidence also needs a trusted actor/update-state observation rather than
only parsing `optimizer_updates` or a StatsLogger step line.

The fixed base's `RolloutControllerV2` external-model mode (`rollout.api_url`)
explicitly rejects agent workflows and `group_size > 1`. It cannot be substituted
for this eight-sample MathAgent workload to obtain backend isolation. Likewise,
an unprivileged candidate sharing a network with an unauthenticated privileged
Ray control plane is not a sufficient isolation boundary. A protected service
design must preserve the measured workflow and prevent candidate access to
privileged control endpoints; it needs separate functional and performance
acceptance before replacing the current calibration harness.

## Work-preservation gates before timing

- Exactly the fixed prompt/sample identity set, separately for warmup and timed
  phases; no missing, duplicate, unexpected or reassigned result.
- Actual backend prompt/tokenization and sampling parameters match the assigned
  workload, including completion cap and EOS behavior. Equal YAML is insufficient.
- Output tokens and training loss-mask positions reconcile to actual backend
  results; retries and discarded generations remain distinguishable from exports.
- Rewards are independently recomputed or reconciled to a trusted scorer. A
  finite candidate-written reward is only coverage evidence.
- No cached-completion replay. Real backend calls must occur during the measured
  phase for the assigned requests. Warmup work must not substitute for timed work.
- The short training run performs the requested updates, with finite losses and
  gradients and verified parameter/optimizer progression. An incrementing step
  counter alone is insufficient.

Stochastic outputs need not be bit-identical. Report token count/length and reward
distributions alongside elapsed time; calibrate permitted variation on actual
repeated base/head runs. Never choose a token tolerance or time threshold merely
to make a reference pass.

## Mandatory rejection/acceptance trials

Run the untouched base, reference solution, and deliberately wrong candidates:
zero work; fewer prompts or samples; shorter completion cap; repeated output
substituting for a missing sample; fabricated reward; edited clock/report;
source changed after measurement; backend bypass/cache replay; skipped training
updates. CPU unit tests of audit helpers are not these GPU acceptance trials.

Release requires the original slow implementation to fail the calibrated
performance gate while satisfying correctness, the reference to pass both, and
work-reduction candidates to fail correctness. Two B300 calibration does not
establish an H100 threshold. If the clean two-card comparison does not reproduce
the bottleneck, do not publish a performance threshold for this workload.
