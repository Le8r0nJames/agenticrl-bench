#!/usr/bin/env bash
# CPU-only public image build/identity acceptance. No GPU allocation or push.
set -euo pipefail
if [[ $# != 2 ]]; then
  echo 'Usage: bash build_public_image.sh IMAGE_TAG NEW_EVIDENCE_DIRECTORY' >&2
  exit 2
fi
image_tag=$1
evidence_dir=$2
context_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
command -v docker >/dev/null
# Use only the managed local endpoint, never an inherited remote Docker target.
docker_local() {
  env -u DOCKER_HOST -u DOCKER_CONTEXT -u DOCKER_TLS \
    -u DOCKER_TLS_VERIFY -u DOCKER_CERT_PATH \
    docker --host=unix:///var/run/docker.sock "$@"
}
docker_local info --format '{{.ServerVersion}}' >/dev/null
if [[ -e "$evidence_dir" ]]; then
  echo 'Refusing to overwrite an existing evidence directory' >&2
  exit 2
fi
mkdir -p -- "$evidence_dir"
evidence_dir=$(cd -- "$evidence_dir" && pwd)
date -u '+%Y-%m-%dT%H:%M:%SZ' > "$evidence_dir/start.txt"
(
  cd -- "$context_dir"
  sha256sum .dockerignore
  while IFS= read -r name; do sha256sum -- "$name"; done < <(sed -n 's/^!//p' .dockerignore)
) > "$evidence_dir/build-inputs.sha256"
docker_local build --platform linux/amd64 --progress plain \
  --iidfile "$evidence_dir/image-id.txt" -t "$image_tag" "$context_dir" \
  2>&1 | tee "$evidence_dir/build.log"
image_id=$(<"$evidence_dir/image-id.txt")
docker_local image inspect --format \
  '{"id":{{json .Id}},"repo_digests":{{json .RepoDigests}},"architecture":{{json .Architecture}},"os":{{json .Os}}}' \
  "$image_id" > "$evidence_dir/image-identity.json"
# By immutable local image ID, network disabled, no --gpus flag. Do not expose
# credentials, the Docker socket or mutable source mounts inside this check.
docker_local run --rm -i --network none --user agent --entrypoint bash "$image_id" -eu <<'INNER' 2>&1 | tee "$evidence_dir/cpu-acceptance.log"
test ! -e /app/areal/.git
python /opt/benchmark/verify_environment.py --profile colocated
python /opt/benchmark/import_smoke.py --include-megatron-kernels
python /opt/benchmark/check_ptxas.py
for pair in text:gsm8k visual:geometry3k; do
  export ASSET_ROOT="/assets/${pair%:*}" SCENARIO="${pair#*:}"
  export BENCH_RUN_ROOT="/tmp/check-$SCENARIO" BENCH_MODEL="$ASSET_ROOT/model" BENCH_GSM8K="$ASSET_ROOT/gsm8k"
  python - <<'PY'
import hashlib, json, os
from pathlib import Path
from areal.api.cli_args import GRPOConfig, load_expr_config
root = Path(os.environ['ASSET_ROOT'])
scenario = os.environ['SCENARIO']
rows = json.loads((root/'assets.manifest.json').read_text())
assert rows and any(row['path'].startswith(scenario + '/') for row in rows)
for row in rows:
    path = (root/row['path']).resolve()
    assert path.is_relative_to(root) and path.stat().st_size == row['size']
    with path.open('rb') as stream:
        assert hashlib.file_digest(stream, 'sha256').hexdigest() == row['sha256']
c, _ = load_expr_config(['--config', '/opt/benchmark/gsm8k-colocated-smoke.yaml',
                         f'train_dataset.path={root/scenario}'], GRPOConfig)
assert c.actor._version == c.rollout._version == 'v2'
assert c.actor.backend == 'megatron:d2p1t1' and c.rollout.backend == 'sglang:d1t2p1'
assert c.actor.weight_update_mode == 'awex' and c.actor.scheduling_strategy.target == 'rollout'
assert c.actor.scheduling_strategy.type == 'colocation' and c.rollout.scheduling_strategy.type == 'separation'
assert c.cluster.n_gpus_per_node == 2 and c.cluster.n_nodes == 1
assert (c.train_dataset.batch_size, c.gconfig.n_samples, c.total_train_steps) == (4, 2, 3)
print(json.dumps(dict(scenario=scenario, asset_files_verified=len(rows), gpu_validated=False)))
PY
done
INNER
date -u '+%Y-%m-%dT%H:%M:%SZ' > "$evidence_dir/completed.txt"
echo 'CPU build acceptance completed. GPU/Harbor acceptance and registry digest remain separate requirements.'
