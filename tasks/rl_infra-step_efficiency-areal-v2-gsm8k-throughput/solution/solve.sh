#!/usr/bin/env bash
# Apply the complete public PR diff; do not change benchmark workload or grader.
set -euo pipefail
repo=${1:-/app/areal}
[[ -d "$repo/areal" ]] || { echo 'Missing candidate source export' >&2; exit 2; }
solution_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
expected=c9ff3eace1ee735ae07cfc3d443dd145f524e264e71e979f4aef4be02a7f5cf7
actual=$(sha256sum "$solution_dir/pr2055.patch")
[[ ${actual%% *} == "$expected" ]] || { echo 'Reference patch checksum mismatch' >&2; exit 1; }
cd -- "$repo"
# The candidate image contains an archive without .git. Verify the preimages
# that this patch will touch rather than initializing a repository in it.
sha256sum --check "$solution_dir/preimages.sha256"
[[ ! -e tests/v2/inference_service/test_generation_client_pools.py ]]
repo=.
git -C "$repo" apply --check "$solution_dir/pr2055.patch"
git -C "$repo" apply "$solution_dir/pr2055.patch"
echo 'Applied #2055. Performance and training acceptance must be run separately.'
