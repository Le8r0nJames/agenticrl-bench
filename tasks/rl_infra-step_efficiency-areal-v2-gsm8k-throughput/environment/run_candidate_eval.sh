#!/usr/bin/env bash
# Developer feedback only: NOT a trusted verifier or a GPU job submitter.
# Run only in an isolated benchmark container with exactly two allocated GPUs.
set -euo pipefail
echo 'BLOCKED: historical FSDP separation/eval is not the required V2 Megatron colocated full-GRPO task. No GPU work started.' >&2
exit 2
# Historical implementation retained below for provenance, not an active entry point.
repo=${1:?candidate source checkout}
output=${2:?new absolute output directory}
case "$output" in /*) ;; *) echo 'Output must be absolute' >&2; exit 2;; esac
test ! -e "$output"
root=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$repo" && pwd)
mkdir -p "$output"
export PYTHONPATH="$repo" PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 AREAL_ALLOW_DEFAULT_ADMIN_KEY=1
python "$root/verify_environment.py" --require-gpu
python "$root/prepare_config.py" --repo "$repo" \
  --model-dir /assets/model --data-dir /assets/gsm8k \
  --output-root "$output/results" --output "$output/train.yaml" --mode eval
cd "$repo"
ray start --head --num-gpus=2 --disable-usage-stats
trap 'ray stop --force' EXIT
timeout --signal=TERM --kill-after=10 180 python "$root/attest_worker_source.py" \
  --repo "$repo" --output "$output/worker-source.json"
timeout --signal=TERM --kill-after=30 2400 python "$root/eval_arm.py" \
  --config "$output/train.yaml" --output "$output/eval-probe.jsonl" \
  --warmup-groups 128 --groups 1319 --window 128 --drain 16
