# Megatron colocated environment readiness

The historical public-dependency environment is NOT ready for the proposed
Qwen3.5 text/visual migration task. Metadata inspection found these missing:

- transformer-engine
- transformer-engine-torch
- flash-linear-attention

The tested inventory otherwise contains torch 2.9.1+cu129, SGLang 0.5.10.post1,
sglang-kernel 0.4.1+cu130, AWEX 0.9.0, Megatron Core 0.19.0, mbridge 0.15.1,
Transformers 5.3.0 and torch-memory-saver 0.0.9. Version presence is not ABI proof.

## Evidence and implications

At the frozen mbridge source, core/llm_bridge.py requests Transformer Engine
layer specifications. models/qwen3_5/base_bridge.py selects Megatron's experimental
attention variant. Megatron Core's ssm/gated_delta_net/common.py conditionally
imports FLA convolution and gated-delta-rule kernels; gdn.py uses the FLA rule
outside deterministic mode. Importing the top-level engine alone does not
establish that these paths work.

The fixed AReaL pyproject excludes Transformer Engine from normal uv resolution;
its Dockerfile separately installs that extension from a floating stable ref.
Do not copy that floating installation into the benchmark. Choose and record a
compatible immutable source/wheel plus build hashes and test its B300 kernels.
Do not enable deterministic mode or use a different backend to hide missing FLA.

## Ordered checks

1. Use audit_megatron_environment.py against the exact environment's site-packages.
   Missing distributions cause a nonzero exit. This check reads metadata only.
2. Pin and install the missing dependencies in a new environment; preserve old
   snapshots. Re-export the full distribution inventory and hashes. A recipe
   with absent extensions is not accepted merely because pip resolution succeeds.
3. In the target CUDA image, run import_smoke.py --include-inference
   --include-megatron-kernels. Check actual native extension loading and FLA
   availability. This is still not a forward/backward test.
4. Exercise model construction, forward/backward and AWEX transfers on the target
   GPUs, followed by full GRPO cycles for both controllers and input modalities.
5. Build the public image, inspect agent visibility and repeat the GPU acceptance
   by its immutable digest. Only then enable the currently blocked launchers.

## Dependency candidates and builder result

fla.lock now pins FLA and fla-core 0.4.2 wheels using hashes from the fixed
AReaL uv.lock. A separate small target directory successfully installed both
with hash verification and no dependency re-resolution. Old environments were
not modified. Installation is not a GDN kernel or model acceptance result.

te-candidate.lock records a proposed TE 2.12.0 Python wheel, cu12 core wheel and
torch-extension source archive, with hashes from PyPI. This is NOT a full
dependency lock or an accepted TE version. In particular onnx, onnxscript and
nvdlfw-inspect dependencies still require a pinned closure, and the compiled
torch extension needs a recorded wheel hash and actual ABI/GPU verification.
This candidate is not installed and is not copied into the candidate image.

check_native_build.py rejects mismatched compiler versions before compilation.
The checked workstation has nvcc 12.4 versus target Torch CUDA 12.9 and less than
5 GiB free workspace space. It also has no Docker client or managed socket.
Use a supported builder with matching toolchain and adequate space; do not
rebuild CUDA or upgrade Torch in the frozen experiment environment to bypass it.
No public image was built or GPU job submitted during this audit.

## Development without a new image build

prepare_candidate_venv.py creates an exclusive new prefix using managed Python
3.12.12 and installs the frozen base, SGLang kernel, Megatron Core and FLA locks.
It never inherits the container's Python packages, changes a previous venv,
starts a GPU workload or retries a failed installation. Use a cache on adequately
sized shared storage. Each stage writes a log and preparation.json records
input hashes and return codes. Even a successful script reports native training
incomplete: mbridge and TE construction/closure and GPU tests are separate.

An existing container may supply system libraries and a compatible compiler for
later checks, but record its immutable image identity and loaded library paths.
Do not claim that this internal-container development route is the accepted
public benchmark image. Freeze any compiled wheel before reusing it across arms.

## Private compiler and native build preparation

The first GPU preflight failed before candidate Python execution: uv's managed
interpreter lived outside the shared mount. Preparation now sets
UV_PYTHON_INSTALL_DIR inside the exclusive prefix and verifies the resulting
interpreter path before installing packages. CPU regression coverage includes
rejecting an absent/shared-path-external interpreter. This fix has not yet passed
a second GPU preflight.

prepare_cuda_toolchain.py installs NVIDIA's public CUDA 12.9 redistributables
into a separate prefix, verifying each archive SHA256. The installed compiler
reports 12.9.86 and passes the Torch 2.9.1+cu129 compiler/space precheck.
It does not alter system CUDA or require a GPU.

te-build-deps.lock freezes the TE build dependency closure under the original
requirements.lock constraints. te-build-overrides.txt preserves the upstream
AReaL cuDNN 9.19.0.56 vision override, rather than silently replacing it with
Torch's declared 9.10.2.21 dependency. Ordinary pip checks will report this
intentional metadata conflict; it still requires actual ABI/kernel validation.

build_te_wheel.py builds the hash-checked TE 2.12.0 torch-binding source in the
selected venv, with four compiler workers, a private build directory, and an
1800-second CPU build limit. It saves the build log and resulting wheel hashes.
Install te-core.lock and te-build-deps.lock first. Neither dependency installation
nor a successful wheel build constitutes Megatron/model/GRPO acceptance.

The CPU build completed successfully after explicitly adding CUDA library header
and library directories from the selected venv's NVIDIA wheels. The first build
had failed on missing cusparse.h; no package version change was needed.
The resulting cp312 Linux x86_64 TE 2.12.0 wheel SHA256 is
36877be03a770b690143485b2c3dd632bdc991a938437a3262211c881673b071.
After installation, transformer_engine.pytorch and transformer_engine_torch
both imported successfully with Torch 2.9.1+cu129 on the CPU build host.
The required-distribution audit reports no missing distributions. GPU execution,
model forward/backward and end-to-end colocation remain unvalidated.

Additional CPU imports passed for FLA gated_delta_rule, Megatron GDN common,
and mbridge's Qwen3.5 bridge. However, Megatron Core 0.19.0's clip_grads imports
multi_tensor_scale_tensor from TE optimizers; TE 2.12.0 does not export it.
The ImportError takes the local gradient-clipping fallback path (Apex absent).
Do not interpret the misleading "TE not installed" warning as missing metadata,
or silently accept this fallback for a performance benchmark. Resolve and record
the supported version pair before performance calibration. No GPU kernels have
been exercised by these CPU import checks.

## TE 2.14 compatibility follow-up

Inspection of published TE frontend wheels found that 2.13.0 lacks the required
multi_tensor_scale_tensor export and 2.14.0 provides it. A separate candidate
environment retains the original Torch/MCore/SGLang/AWEX pins and uses
te214-core.lock with a source-built TE 2.14.0 Torch extension. The public sdist
selects its cu12/core dependency from the build environment's Torch CUDA version;
the PyPI sdist metadata alone may instead report cu13 from the publishing host.

The 2.14.0 wheel built successfully with the same private CUDA 12.9 compiler:
SHA256 3269907622caf8934e7df5a3ba3550bc884e4e00565255b664bb2ffae8524823.
CPU verification confirmed native extension loading and exact function identity
for MCore's gradient norm and tensor scaling against TE's implementations. The
checks now reject a missing API or silent local fallback; four new CPU tests
cover this behavior. TE's frontend must be imported before the native extension
name because the frontend loads/registers the packaged extension.
Subsequent two-device preflight: both ranks ran a BF16 TE linear forward and
backward with finite results and completed an NCCL all-reduce. This supersedes
the earlier CPU-only status for those operators, not for the entire model.
The first full training attempt stopped in dataset preparation before model
initialization. It observed zero optimizer updates and cannot supply a timing
baseline. See PUBLIC-STATUS.md for the training-entry fix and remaining gates.
