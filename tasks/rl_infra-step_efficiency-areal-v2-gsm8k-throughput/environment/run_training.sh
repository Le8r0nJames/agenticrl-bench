#!/usr/bin/env bash
# Inside an isolated, provisioned two-GPU container; never submits a job.
set -euo pipefail
echo 'BLOCKED: colocated full-GRPO runtime and reviewed workload are not accepted yet. No GPU work started.' >&2
exit 2
# Historical launcher retained below; do not use as target-task acceptance.
repo=${1:?checkout path}
config=${2:?generated YAML}
expected=${3:?fixed commit SHA}
root=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$repo" && pwd)
config=$(realpath "$config")
test "$(git -C "$repo" rev-parse HEAD)" = "$expected"
test -z "$(git -C "$repo" status --porcelain --untracked-files=no)"
export PYTHONPATH="$repo"
export AREAL_ALLOW_DEFAULT_ADMIN_KEY=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$repo"
ray start --head --num-gpus=2 --disable-usage-stats
trap 'ray stop' EXIT
timeout --signal=TERM --kill-after=10 180 python "$root/attest_worker_source.py" \
  --repo "$repo" --output "${config}.worker-source.json"
python -m examples.math.gsm8k_rl --config "$config"
