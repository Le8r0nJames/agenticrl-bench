#!/usr/bin/env bash
# CPU-only public image build/identity acceptance. No GPU allocation or push.
set -euo pipefail
echo 'BLOCKED: the retained image recipe was prepared for auxiliary FSDP eval; Megatron colocated dependencies require acceptance.' >&2
exit 2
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
  sha256sum Dockerfile requirements.lock wheel-constraints.txt toolchain.lock \
    kernel-cu130.lock awex-imports.lock provenance.json calibration-distributions.json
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
docker_local run --rm --network none --entrypoint bash "$image_id" -euc '
  # Dockerfile intentionally transfers the clean checkout to the agent user.
  # Permit only that exact checkout for this root-owned build acceptance.
  export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0=/app/areal
  test "$(git -C /app/areal rev-parse HEAD)" = e52cf9d1d0f1a5ef3ea5882808ebedbca4be1962
  test -z "$(git -C /app/areal status --porcelain)"
  python /opt/benchmark/verify_environment.py
  python /opt/benchmark/import_smoke.py
  python /opt/benchmark/check_ptxas.py
  python -c '\''import hashlib,json,pathlib
root=pathlib.Path("/assets")
rows=json.loads((root/"assets.manifest.json").read_text())
assert rows
for row in rows:
    path=(root/row["path"]).resolve()
    assert path.is_relative_to(root) and path.is_file()
    assert path.stat().st_size == row["size"]
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream,"sha256").hexdigest() == row["sha256"]
print(json.dumps({"asset_files_verified":len(rows),"gpu_validated":False}))'\''
  python /opt/benchmark/prepare_config.py --repo /app/areal \
    --model-dir /assets/model --data-dir /assets/gsm8k --output-root /tmp/results \
    --output /tmp/train.yaml --mode train
  python -c '\''from areal.api.cli_args import GRPOConfig,load_expr_config
c,_=load_expr_config(["--config","/tmp/train.yaml"],GRPOConfig)
assert c.actor._version == c.rollout._version == "v2"
assert c.cluster.n_gpus_per_node == 2
assert c.train_dataset.batch_size == 128 and c.gconfig.n_samples == 8
print("base training config parsed; no Ray or GPU started")'\''
' 2>&1 | tee "$evidence_dir/cpu-acceptance.log"
date -u '+%Y-%m-%dT%H:%M:%SZ' > "$evidence_dir/completed.txt"
echo 'CPU build acceptance completed. GPU/Harbor acceptance and registry digest remain separate requirements.'
