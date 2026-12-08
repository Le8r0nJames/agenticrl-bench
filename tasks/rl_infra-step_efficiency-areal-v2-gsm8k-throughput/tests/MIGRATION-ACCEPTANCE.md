# Migration gate acceptance design (maintainer-only)

The artifact is repaired V2 source, not an agent-authored checker. Keep the
existing task directory stable for now; its GSM8K-only name is historical.
Harbor 0.23.0 and run/run.sh supply the coding-agent harness. Do not build a
second coding-agent launcher or custom model-API loop.

## Experimental matrix

For each text/visual scenario, compare:

1. Fixed reference code with V1 controllers.
2. Fixed initial code with V2 controllers.
3. Candidate/reference-repair code with V2 controllers.

Prefer the same fixed source snapshot for V1 and original V2; freeze any
controller-specific configuration differences. This is a plan, not proof both
controllers support the chosen model. Dependencies, model checkpoint, optimizer,
data and work budget must match. Any compatibility patch must be recorded and
shared where applicable; do not silently move to a newer AReaL release.

The historical transport patch is only a candidate repair. It is NOT yet an
accepted oracle for either new workload. Original V2 must first demonstrate a
reproducible violation; do not manufacture a threshold just to make it fail.

## Two kinds of correctness

Full fresh-generation training establishes deployment, memory lifecycle,
completed updates and next-rollout weight use. Do not demand byte-identical
stochastic samples or equal short-run reward.

Controlled request/gradient probes can supplement those full runs for numerical
equivalence and loss-mask checks. They cannot replace full-cycle timing or use
replay to evade the real lifecycle. Establish tolerances empirically.

Visual probes must establish that image bytes, preprocessing configuration,
vision inputs and text targets correspond to the assigned examples, and that
the prescribed vision freeze/train policy is honored. A blank-image or text-only
substitution must fail. The CPU work-receipt component now checks ordered,
per-image SHA256 identities for decoded pixels, processor settings and actual
per-example tensors against separate actor and rollout references. Use
`visual_identity.tensor_identity` on contiguous little-endian tensor bytes.
For `image_sha256`, compare the decoded RGB image as a uint8 tensor with shape
(height, width, 3), not a PNG or its base64 representation: lossless re-encoding
is legitimate. Derive the expected pixels from the pinned parquet by replaying
the RL dataset transformation (448×448 center crop with zero-padding as needed,
RGB conversion, default Pillow JPEG encode/decode). Comparing the backend to
the raw parquet image or the 512×512 SFT crop would reject a correct run.
Do not trust a candidate-supplied URL. Processor identities must cover the
resolved preprocessing settings. No live visual observer or GPU validation of
this contract exists yet; the CPU assertions cannot prove model execution.

To compare the independently derived pixels to the native request payload,
run this from the task root in the pinned training environment with
`PYTHONPATH` set to the **trusted common** AReaL checkout (not a submission):

```bash
python tests/probe_geometry_input.py --compare-native \
  --model /assets/visual/model \
  --train-parquet /assets/visual/geometry3k/data/train-00000-of-00001.parquet
```

This verifies the parquet hash, uses the native RL loader with `train[:32]`
and max length 1024, and decodes the actual image URLs from the agent message
builder. It must match all 32 image assignments, in order. It does not send a
GPU generation request.

## Performance and budget

Report per-scenario rollout time, total step time, generated tokens, training
time, weight-sync time, peak memory, errors and coverage. All scenarios must
pass; no averaging a text speedup against a visual regression. Repeated,
fresh-process measurements and frozen warmup rules precede threshold selection.

Two B300 GPUs maximum concurrently. Eight hours is the coding-agent wall-clock
limit, not an implemented GPU-hour meter. Trusted final measurement must either
fit the same GPU allocation/time window or receive a separately declared,
bounded allocation; the current CPU verifier cannot create GPU evidence.

## Remaining wiring

The submitted source is now listed in task.toml artifacts. Harbor's normal
artifact copy does not establish integrity: quiescing, immutable capture,
trusted execution and authentic receipt collection remain mandatory.
Existing verify_bundle.py still models auxiliary warmup/eval receipts; do not
enable it as the migration grader without integrating full-cycle and visual
records. tests/entrypoint.py continues to fail closed.
