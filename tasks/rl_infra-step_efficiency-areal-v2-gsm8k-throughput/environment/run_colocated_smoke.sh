#!/usr/bin/env bash
# On an allocated two-GPU node, with the candidate venv already activated:
# bash run_colocated_smoke.sh {gsm8k|geometry3k} ASSET_ROOT NEW_RUN_ROOT
set -euo pipefail
check_only=false
if [[ ${1:-} == --check-config ]]; then
  check_only=true
  shift
fi
[[ $# == 3 ]] || { echo "usage: $0 {gsm8k|geometry3k} ASSET_ROOT NEW_RUN_ROOT" >&2; exit 2; }
scenario=$1
controller=${BENCH_CONTROLLER:-v2}
case "$controller" in v1|v2) ;; *) exit 2 ;; esac
placement=(actor.scheduling_strategy.type=colocation actor.scheduling_strategy.target=rollout
           rollout.scheduling_strategy.type=separation rollout.scheduling_strategy.target=null)
if [[ $controller == v1 ]]; then
  # V1 forks rollout from actor; V2 forks actor from rollout.
  placement=(actor.scheduling_strategy.type=separation actor.scheduling_strategy.target=null
             rollout.scheduling_strategy.type=colocation rollout.scheduling_strategy.target=actor)
fi
case "$scenario" in gsm8k|geometry3k) ;; *) exit 2 ;; esac
: "${BENCH_AREAL:?set the absolute fixed AReaL source directory}"
[[ $BENCH_AREAL == /* && -f $BENCH_AREAL/areal/__init__.py ]]
dir=$(cd -- "$(dirname -- "$0")" && pwd)
assets=$(realpath -e -- "$2")
export BENCH_MODEL="$assets/model"
dataset="$assets/$scenario"
[[ -f $BENCH_MODEL/config.json && -d $dataset ]]
export BENCH_RUN_ROOT
BENCH_RUN_ROOT=$(realpath -m -- "$3")
# Reserve the output root atomically; never append a fresh smoke to old data.
mkdir -- "$BENCH_RUN_ROOT"
export PYTHONPATH="$BENCH_AREAL" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="$BENCH_RUN_ROOT/hf-cache" TRITON_CACHE_DIR="$BENCH_RUN_ROOT/triton-cache"
export AREAL_ALLOW_DEFAULT_ADMIN_KEY=1 PYTHONUNBUFFERED=1
export BENCH_GSM8K="$assets/gsm8k"
# A child launched with python -m searches the working directory before
# PYTHONPATH. Do not let an unrelated AIS checkout shadow the selected arm.
cd -- "$BENCH_AREAL"
set -- --config "$dir/gsm8k-colocated-smoke.yaml" \
    "experiment_name=migration-$controller-qwen35-$scenario-smoke" "train_dataset.path=$dataset" \
    "actor._version=$controller" "rollout._version=$controller" "${placement[@]}"
if "$check_only"; then set -- --check-config "$@"; fi
exec python "$dir/train_colocated.py" "$@"
