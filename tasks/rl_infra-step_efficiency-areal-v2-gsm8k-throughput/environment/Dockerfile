# Public candidate environment; build and GPU acceptance are still pending.
# nvidia/cuda:13.0.2-devel-ubuntu24.04, linux/amd64 manifest verified 2026-12-07.
# CUDA 13 user libraries are required by the SM103-capable SGLang kernel wheel.
FROM nvidia/cuda@sha256:0eee3094c71518ad31d011a594ae6ed6de72959ee07e318cb31cffe71690e90c AS source-export
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates
# Export the common colocation integration, without the performance change.
# Use immutable object identities rather than the tip of a development branch.
RUN git init /build/areal \
    && git -C /build/areal fetch --depth=1 https://github.com/areal-project/AReaL.git eee15b8e3d24e4a76c84b08ce1b58611b1bab934 \
    && test "$(git -C /build/areal rev-parse FETCH_HEAD^{tree})" = 036b23c0a350cb31baacb9319931fd31632eae4f \
    && mkdir -p /export/areal \
    && git -C /build/areal archive --output=/build/areal.tar FETCH_HEAD \
    && tar -xf /build/areal.tar -C /export/areal
RUN git clone https://github.com/ISEEKYAN/mbridge.git /build/mbridge \
    && test "$(git -C /build/mbridge rev-parse 310e8fb35ccf4fcd4419d32973e563a6d43ee5fb^{tree})" = 863da2e9da0b045b5f9ca55925197464bc25be11 \
    && mkdir -p /export/mbridge \
    && git -C /build/mbridge archive --output=/build/mbridge.tar 310e8fb35ccf4fcd4419d32973e563a6d43ee5fb \
    && tar -xf /build/mbridge.tar -C /export/mbridge

FROM nvidia/cuda@sha256:0eee3094c71518ad31d011a594ae6ed6de72959ee07e318cb31cffe71690e90c AS candidate
USER root
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates util-linux python3 python3-venv build-essential libnuma1 \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/bootstrap \
    && /opt/bootstrap/bin/pip install uv==0.11.8
ENV PATH="/opt/bootstrap/bin:${PATH}" UV_PYTHON_INSTALL_DIR=/opt/benchmark/python
COPY requirements.lock /opt/benchmark/requirements.lock
COPY wheel-constraints.txt /opt/benchmark/wheel-constraints.txt
COPY toolchain.lock /opt/benchmark/toolchain.lock
COPY kernel-cu130.lock /opt/benchmark/kernel-cu130.lock
COPY awex-imports.lock /opt/benchmark/awex-imports.lock
# Isolate Python packages from the image; retain its system CUDA toolchain.
RUN uv venv --python 3.12.12 --managed-python /opt/benchmark/venv \
    && uv pip install --python /opt/benchmark/venv/bin/python --require-hashes --no-deps \
       --index-url https://pypi.org/simple -r /opt/benchmark/requirements.lock \
       -c /opt/benchmark/wheel-constraints.txt \
    && uv pip install --python /opt/benchmark/venv/bin/python --require-hashes --no-deps \
       -r /opt/benchmark/kernel-cu130.lock \
    && uv pip install --python /opt/benchmark/venv/bin/python --require-hashes --no-deps \
       --index-url https://pypi.org/simple -r /opt/benchmark/awex-imports.lock
# --no-deps is intentional: the complete exported closure already includes
# upstream [tool.uv].override-dependencies (e.g. torchao=0.15 vs SGLang's 0.9).
# Re-solving wheel metadata would discard those overrides. Runtime validation
# remains mandatory; this does not imply every upstream override is compatible.
ENV PATH="/opt/benchmark/venv/bin:${PATH}"
# Pin mbridge to the exact fixed-base uv.lock source, with no dependency solve.
COPY --from=source-export /export/mbridge /opt/benchmark/mbridge-source
RUN SOURCE_DATE_EPOCH=1777026971 uv pip install --python /opt/benchmark/venv/bin/python \
       --no-deps --no-build-isolation /opt/benchmark/mbridge-source
RUN uv pip install --python /opt/benchmark/venv/bin/python --target /opt/benchmark/toolchain \
    --require-hashes --no-deps --index-url https://pypi.org/simple -r /opt/benchmark/toolchain.lock
ENV TRITON_PTXAS_PATH=/opt/benchmark/toolchain/nvidia/cuda_nvcc/bin/ptxas
COPY --from=source-export /export/areal /app/areal
ENV PYTHONPATH=/app/areal
COPY colocated-distributions.json colocated-gsm8k-pins.json colocated-geometry3k-pins.json fla.lock te214-core.lock te-build-deps.lock prepare_cuda_toolchain.py build_te_wheel.py run_colocated_smoke.sh train_colocated.py gsm8k-colocated-smoke.yaml /opt/benchmark/
RUN cd /opt/benchmark && uv pip install --python /opt/benchmark/venv/bin/python --require-hashes --no-deps \
    --index-url https://pypi.org/simple -r fla.lock -r te214-core.lock -r te-build-deps.lock \
    && python prepare_cuda_toolchain.py --prefix /opt/benchmark/cuda129 \
    && python build_te_wheel.py --version 2.14.0 --venv /opt/benchmark/venv --cuda /opt/benchmark/cuda129/cuda --output /opt/benchmark/te-build \
    && uv pip install --python /opt/benchmark/venv/bin/python --no-deps /opt/benchmark/te-build/wheels/*.whl
ENV BENCH_AREAL=/app/areal CUDA_HOME=/opt/benchmark/cuda129/cuda TRITON_PTXAS_BLACKWELL_PATH=/opt/benchmark/cuda129/cuda/bin/ptxas
RUN uv pip freeze --python /opt/benchmark/venv/bin/python > /opt/benchmark/installed.freeze
COPY asset-pins.json prepare_config.py validate_training_config.py fetch_assets.py verify_environment.py check_ptxas.py import_smoke.py /opt/benchmark/
COPY calibration-distributions.json /opt/benchmark/calibration-distributions.json
RUN python /opt/benchmark/verify_environment.py --profile colocated
RUN python /opt/benchmark/import_smoke.py --include-megatron-kernels
RUN python /opt/benchmark/check_ptxas.py
RUN python /opt/benchmark/fetch_assets.py --profile colocated-gsm8k --root /assets/text \
    && python /opt/benchmark/fetch_assets.py --profile colocated-geometry3k --root /assets/visual
# Agent edits only its source checkout and notes. Public workload/asset files
# remain root-owned. This is a prerequisite, not a complete verifier boundary:
# never run candidate Python as root or accept agent-written timing as trusted.
RUN useradd --create-home --shell /bin/bash agent \
    && chown -R agent:agent /app/areal \
    && install -o agent -g agent -m 0644 /dev/null /app/NOTES.md \
    && chmod 0755 /app /opt/benchmark /assets \
    && chmod -R go-w /opt/benchmark /assets \
    && runuser -u agent -- test -w /app/areal/areal/v2/inference_service/controller/workflow.py \
    && runuser -u agent -- test -w /app/NOTES.md \
    && runuser -u agent -- test ! -w /opt/benchmark/prepare_config.py \
    && runuser -u agent -- test -r /assets/text/model/config.json \
    && runuser -u agent -- test ! -w /assets/text/model/config.json
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
ENV HF_HOME=/home/agent/.cache/huggingface
WORKDIR /app
RUN test ! -e /app/areal/.git \
    && test ! -e /opt/benchmark/mbridge-source/.git \
    && test ! -e /opt/benchmark/provenance.json
# An independent root-owned verifier is still required in the final packaging.
# This Dockerfile alone is not yet the complete benchmark image.
