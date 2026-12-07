#!/usr/bin/env bash
set -euo pipefail
target=${1:?new virtualenv path}
interpreter=${2:?CPython 3.12 interpreter path}
root=$(cd "$(dirname "$0")" && pwd)
test ! -e "$target"
uv venv --python "$interpreter" "$target"
uv pip install --python "$target/bin/python" --no-deps --require-hashes \
  --index-url https://pypi.org/simple \
  -r "$root/requirements.lock" -c "$root/wheel-constraints.txt"
# Match the public Docker recipe, including the diagnosed SM103 kernel and the
# eager V2 training-factory imports. Do not silently reuse an older environment.
uv pip install --python "$target/bin/python" --no-deps --require-hashes \
  -r "$root/kernel-cu130.lock"
uv pip install --python "$target/bin/python" --no-deps --require-hashes \
  --index-url https://pypi.org/simple -r "$root/awex-imports.lock"
git clone https://github.com/ISEEKYAN/mbridge.git "$target/mbridge-source"
git -C "$target/mbridge-source" checkout --detach 310e8fb35ccf4fcd4419d32973e563a6d43ee5fb
test "$(git -C "$target/mbridge-source" rev-parse 'HEAD^{tree}')" = 863da2e9da0b045b5f9ca55925197464bc25be11
SOURCE_DATE_EPOCH=1777026971 uv pip install --python "$target/bin/python" \
  --no-deps --no-build-isolation "$target/mbridge-source"
uv pip install --python "$target/bin/python" --target "$target/toolchain" \
  --no-deps --require-hashes --index-url https://pypi.org/simple -r "$root/toolchain.lock"
export TRITON_PTXAS_PATH="$target/toolchain/nvidia/cuda_nvcc/bin/ptxas"
env -u PYTHONPATH PYTHONNOUSERSITE=1 "$target/bin/python" "$root/verify_environment.py"
env -u PYTHONPATH PYTHONNOUSERSITE=1 "$target/bin/python" "$root/check_ptxas.py"
uv pip freeze --python "$target/bin/python" > "$target/installed.freeze"
printf 'Installed environment: %s\nExport TRITON_PTXAS_PATH=%s before running.\n' "$target" "$TRITON_PTXAS_PATH"
