# B300 runtime calibration notes

## Current scope overrides the historical notes below

Target: V2 Megatron/SGLang colocation, AWEX, complete GRPO training cycles.
The old image build, ABBA eval and training launch scripts are disabled pending
colocated runtime acceptance. Commands below document historical auxiliary
work, not executable task instructions. Frozen experiment directories are unchanged.

`prepare_config.py` now takes `--approved-recipe`, `--recipe-sha256` and `--output`.
It checks a fully resolved configuration and copies it byte-for-byte; it supplies
no model, batch, sampling, length or parallelism defaults. The selected recipe
must be agreed separately. `validate_training_config.py` only validates declared
scope and simple two-GPU layouts; physical colocation is not established by YAML.
`historical_prepare_config.py` preserves the previous auxiliary FSDP generator.

Before enabling new launches: fix the agreed workload; parse it with both fixed
AReaL versions; validate Megatron/Bridge, attention kernels, TMS and AWEX on B300;
observe actual role GPU UUIDs; validate real updates and next-rollout versions;
then perform repeated full-cycle calibration. Import-only checks are insufficient.

These observations concern the serving environment, not the #2055 HTTP pool
optimization. Do not include diagnostic instrumentation in timed runs.

## Public image build acceptance (CPU builder required)

```bash
bash environment/build_public_image.sh areal-pr2055:public-candidate /path/to/new-build-evidence
```

This uses the managed local Docker socket, records build input checksums and the
immutable local image ID, then runs offline dependency/import/PTX toolchain,
asset checksum and base training-config checks without requesting GPUs. It
never pushes an image or passes credentials into the container. Keep the build
logs, `image-identity.json`, and `cpu-acceptance.log`; a local image ID is not a
registry digest. The script refuses an existing evidence directory and leaves
failed evidence intact. CPU checks do not establish GPU correctness, head
performance or Harbor verifier acceptance. The current workspace has no Docker
daemon/client, so only shell syntax has been checked here; a real build remains
pending on a supported builder. Review available disk capacity before building
the CUDA image and complete pinned dependency closure.

## Reading the common-server60 diagnostic pair

After both single-arm runs finish, from the task directory:

```bash
python tests/analyze_abba.py /path/to/pair-root --adapted-pair
```

The root must contain `base/arms.jsonl`, `head/arms.jsonl`, and each arm's
`00-base/` or `00-head/` phase summaries and sample audits. This mode requires
128 warmup groups, all 1319 measured groups, eight samples per group, window
128, drain 16, and the exact same server60 source-file hash in both ledgers.
Missing samples, incomplete warmup, wrong source identities or connection
instrumentation reject the comparison. An unfinished run fails rather than
producing a partial speedup. Original run directories are read-only.

The reported ratio is descriptive only: this is a single base/head pair with
a common transport adaptation, not pristine #2055, not an ABBA block, and not
an independently verified score. The default analyzer still requires complete
pristine ABBA blocks. These checks use development ledgers, not trusted backend
attestation, and cannot substitute for the independent verifier.

## Two distinct architecture issues

1. Triton 3.5.1's bundled ptxas is 12.8.93 and rejects `sm_103a`. The separately
   pinned public CUDA 12.9.86 ptxas in `toolchain.lock` assembles that target.
   Set `TRITON_PTXAS_PATH` for this Triton version, and verify the actual binary
   hash, rather than setting an unconsumed architecture-specific variable.
2. The PyPI `sglang-kernel==0.4.1` x86_64 wheel contains no SM103 cubin and no PTX
   in `sgl_kernel/sm100/common_ops.abi3.so`. Its listed targets are SM80, SM89,
   SM90, SM90a, SM100a, and SM120a. During Qwen3-0.6B graph warmup,
   `sgl_kernel.silu_and_mul.default` is the first dispatched op to return CUDA
   status 209. The later exception at `q.contiguous()` is misleading.

Standalone tensor copies, JIT KV-cache writes, fused Q/K norm and RoPE passed;
only checking those operations or a matrix multiply would miss this failure.
A TorchDispatchMode diagnostic checked cudaGetLastError before and after each
operator and located the activation failure. That mode is diagnostic only.

## Same-version public candidate

The upstream [0.4.1 release](https://github.com/sgl-project/whl/releases/tag/v0.4.1)
provides `sglang_kernel-0.4.1+cu130-cp310-abi3-manylinux2014_x86_64.whl`.
Its SHA256 is recorded in `kernel-cu130.lock` and verified against the downloaded
asset. Its common_ops library contains SM80, SM89, SM90, SM100, SM103 and SM120.

An isolated installation of this wheel with Torch 2.9.1+cu129 has passed a BF16
SiLU-and-multiply comparison, full decode and piecewise CUDA graph capture,
and the service health check on the allocated B300. The client probe then failed
serializing a tokenizer BatchEncoding before sending generation: its token IDs
need explicit extraction. Subsequent r15 two-GPU execution has exported actual
GSM8K generations with rewards, after successful adapter imports and endpoint
connection. The completed r15 training log subsequently recorded three GRPO
steps, finite nonzero gradient norms, and three weight-sync timings. This is
training-log evidence, not independent optimizer-state attestation. The head
training smoke, ABBA acceptance and public-container acceptance remain pending.

The wheel needs CUDA 13 libraries, including libcudart.so.13, libnvrtc.so.13,
libcublas.so.13 and libcublasLt.so.13. Merely replacing the Python wheel in a
CUDA-12-only public image is insufficient. The Docker recipe now pins the
linux/amd64 manifest of nvidia/cuda:13.0.2-devel-ubuntu24.04, resolved via Docker
Registry with TLS verification. Its digest is in provenance.json. Actual build
and public-container GPU acceptance are still pending; registry metadata is not
proof that the completed image runs.

Both PR arms must use the same accepted runtime. Keep PR base/head source intact,
retain original failed attempts, and record the final installed package and
shared-library identities separately from the AReaL source identity.

## AWEX eager import dependency

The first two-GPU cu130 training attempt passed inference health, but failed
before training in `awex_report_parallelism`: `No module named 'megatron'`.
The base GSM8K recipe uses `weight_update_mode: xccl`; the V2 inference adapter
imports AWEX model converters, including MCore code. Selecting FSDP as the actor
does not remove that Python import dependency. `awex-imports.lock` pins the
CPython 3.12 wheel of megatron-core 0.19.0 using the fixed base's uv.lock hash.
This is an environment correction applied equally to both arms, not a change
to the training backend, candidate source, or the pool optimization. Its converter
import passed on CPU; r15 subsequently logged successful weight updates. A
trusted parameter/state comparison remains required for scored verification.

The next attempt exposed a second eager import: the training adapter factory
imports `MegatronEngine` before testing whether the actor is FSDP. That engine
imports mbridge. The Docker recipe now installs the exact mbridge source commit
and tree in provenance.json, taken from the same fixed-base uv.lock. A CPU import
of the full MegatronEngine with that source passed; no Transformer Engine/Apex
installation was needed for that import. `import_smoke.py` checks the entire
factory import list, not merely the AWEX MCore converter. This is still an import
check, not evidence of successful parameter transfer or training.

## Public installation entry point

`install_public_env.sh NEW_VENV CPYTHON312` now applies the same requirements,
kernel override, eager-import dependencies and pinned ptxas as the Docker recipe.
It refuses an existing destination, retains the mbridge source identity, and
records the installed freeze. It does not install CUDA 13 system libraries: use
the pinned public CUDA 13 image or an equivalently verified system installation.
Export the printed `TRITON_PTXAS_PATH` when launching either arm. The individual
installation steps were used to construct the r15 environment. A later clean
end-to-end run with uv 0.11.8 exposed an incompatibility: `--require-hashes`
rejects `torchao===0.15.0`. The constraint now uses the exact upstream-lock ABI3
wheel URL and hash, without changing the installed version. The second fresh
installation completed successfully and passed the 344-distribution inventory
and pinned ptxas/SM103 assembly checks. See `clean-install-status.json` in the
task root for retained logs and hashes. Public Docker build and GPU execution
from this new installation remain unverified.

## Observed distribution inventory

`installed-public.freeze` preserves the earlier 342-package environment and is
historical evidence, not the final installation recipe. The later r15–r17
environment has 344 distributions, including the kernel override, Megatron Core
and mbridge. `calibration-distributions.json` records their observed names and
versions. `verify_environment.py` checks the complete normalized distribution
set, exact Python version and absence of external site-packages, not just the
headline libraries. The actual isolated calibration environment passes this
check. Matching version metadata does not attest package-file integrity or
system-library parity; public-image build and GPU acceptance are still required.

## Optional connection-failure diagnosis (not a timed comparison)

### Startup allowance and incomplete ABBA

r17's first base arm finished with 11 missing samples. Its first head arm then
failed before warmup: eval worker creation exceeded the default 30-second ready
timeout, and the worker reported ready roughly 2.5 seconds after the exception.
No head throughput measurement exists from that attempt. `prepare_config.py`
now sets `workers_ready_timeout=300` for both actor and rollout. This is a shared
startup-only configuration adaptation, outside the phase timer; it is not part
of the #2055 source diff. Retain the prior config rather than rewriting it.

`run_abba.py --blocks 1 --single-arm head` permits a specifically labeled
single-arm diagnostic retry to avoid rerunning a known incomplete base before
obtaining any head evidence. It is not a complete ABBA block, and the strict
ABBA analyzer must reject it. All workload, coverage and GPU-cleanup checks
remain enabled. A subsequent valid repeated comparison is still required.

### Exception-chain observation

The r16 and first r17 base arm logged `APIConnectionError` without its cause:
the fixed workflow deliberately omits `exc_info` for connection failures.
Gateway/router logs inspected around the r17 failure contained no corresponding
traceback. That is insufficient to attribute the failure to a particular HTTP
transport subtype or keepalive race.

For a separately identified diagnostic attempt, run the existing eval driver
through `diagnose_connections.py` in the same configured runtime and Ray setup:

```bash
python diagnose_connections.py --output /tmp/new-connection-errors.jsonl \
  --driver /opt/benchmark/eval_arm.py -- \
  --config /tmp/train.yaml --output /tmp/new-eval-probe.jsonl \
  --warmup-groups 128 --groups 1319 --window 128 --drain 16
```

The wrapper observes the controller's existing error log call, preserves its
exception class chain and code locations, and excludes exception messages,
arguments and frame locals. It does not patch AReaL source or retry requests.
It cannot observe remote exceptions that were converted to HTTP responses.
CPU tests verify chained errors and message exclusion; a synthetic error through
the actual fixed-base AReaL workflow logger also retained the expected type chain
without its message. A later real loopback TCP test using the installed OpenAI
SDK and fixed base/head workflow loggers captured
`APIConnectionError -> httpx.RemoteProtocolError -> httpcore.RemoteProtocolError`
in both arms, with exactly one accepted request and no sensitive test fields in
the diagnostic. `check_connection_observer.py` reproduces that CPU test; it
deliberately closes the local server and does not reproduce the GPU-run cause.
r19 exercised the wrapper on GPU but completed its short workload without an
exception; an empty record is not evidence that the original fault is repaired.
Do not apply it to an in-flight calibration or
use its instrumented timings to set a threshold. It is not installed in the
agent-visible public image.
## CPU-only idle connection diagnostic

Use the pinned Python environment; these commands do not allocate GPUs. Run
from the task directory and select fresh output names (existing outputs are
refused). They use temporary loopback ports and close clients and the server.

```bash
python environment/probe_idle_connections.py --rounds 4 --width 128 \
  --body-bytes 0 --server-idle 5 --interval 5 --output /tmp/idle-get.json
python environment/probe_idle_connections.py --rounds 4 --width 128 \
  --body-bytes 4096 --server-idle 5 --interval 5 --output /tmp/idle-post.json
python environment/probe_idle_connections.py --rounds 4 --width 128 \
  --body-bytes 4096 --server-idle 60 --interval 5 --output /tmp/idle-post-server60.json
```

Each command runs four independent client arms: one/eight pools with 30-second
expiry, then one/eight with 1-second expiry. All use the same near-5-second
inter-batch delays and exactly 512 unique requests per arm. Results include
response identity checks, server request count, duplicate count and exception
types; newer records also include distinct client endpoints. Do not compare
these synthetic timings to GPU rollout throughput. Error frequency is
scheduling-sensitive; a zero-error repeat is not proof that a race cannot occur.

The separately retained `keepalive-server60.candidate.patch` is a common
adaptation candidate, not the #2055 solution. The launcher requires
`--server-keepalive60-adaptation` and checks the exact sole file modification in
both clones before running. Its evidence must be labeled adapted base/head;
the pristine ABBA analyzer deliberately rejects it. Do not apply it silently
to historical snapshots or claim GPU correctness from the CPU tests alone.

### Ray source identity correction

The previous launcher started Ray from its caller's working directory while
only setting PYTHONPATH to the selected checkout. A CPU-only real-Ray control
reproduced a controller using the adapted checkout and worker children using
the original checkout: Python `-m`/`-c` prioritizes cwd. Thus historical GPU
results without worker import attestation cannot establish a clean remote-service
base/head contrast, or that the server60 candidate was active and ineffective.
Original run directories remain unchanged.

The launcher now starts Ray with cwd set to the selected checkout, and runs
`attest_worker_source.py` before model initialization. It records and compares
controller-child and Ray-child cwd, import roots, selected file hashes and
effective Uvicorn defaults, failing closed on mismatch. This checks a real Ray
task child, not every future service and not an independent verifier boundary.
Both arms receive this same launch correction; it is not the #2055 solution.
`check_worker_source.py` can reproduce negative (different head/driver cwd) and
positive (same cwd) CPU controls using a private zero-GPU Ray instance.

For read-only live feedback, use `python environment/read_progress.py
--arm-root /absolute/run/00-base`. This emits phase-ledger summaries,
newline-terminated row counts and overlapping log-marker occurrences, never
prompts, generated text, credentials or session IDs. A live snapshot is not
atomic: partial groups are not missing samples until collection completes,
and eight rows alone do not establish unique request/result correspondence.
Use the full phase-partition/sample audit after completion, not these counters,
for coverage decisions. No scoring threshold consumes this live report.

