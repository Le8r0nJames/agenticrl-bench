#!/usr/bin/env bash
# Apply the complete public PR diff; do not change benchmark workload or grader.
set -euo pipefail
echo 'BLOCKED: the historical patch alone is not an accepted solution to the text/visual migration gate.' >&2
exit 2
# Historical reference retained below for maintainer provenance only.
repo=${1:-/app/areal}
solution_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
base=e52cf9d1d0f1a5ef3ea5882808ebedbca4be1962
expected=c9ff3eace1ee735ae07cfc3d443dd145f524e264e71e979f4aef4be02a7f5cf7
actual=$(sha256sum "$solution_dir/pr2055.patch")
[[ ${actual%% *} == "$expected" ]] || { echo 'Reference patch checksum mismatch' >&2; exit 1; }
[[ $(git -C "$repo" rev-parse HEAD) == "$base" ]] || { echo 'Expected fixed PR base' >&2; exit 1; }
[[ -z $(git -C "$repo" status --porcelain) ]] || { echo 'Refusing to overwrite non-clean checkout' >&2; exit 1; }
git -C "$repo" apply --check "$solution_dir/pr2055.patch"
git -C "$repo" apply "$solution_dir/pr2055.patch"
echo 'Applied #2055. Performance and training acceptance must be run separately.'
