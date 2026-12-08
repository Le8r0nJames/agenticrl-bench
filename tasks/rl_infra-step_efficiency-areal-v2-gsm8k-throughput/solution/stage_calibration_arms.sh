#!/usr/bin/env bash
# Maintainer only: stage both clean source exports without modifying the input
# checkout or fetching a moving branch. Absence of READY means do not run.
set -euo pipefail
[[ $# == 2 ]] || { echo "usage: bash $0 LOCAL_AREAL_REPOSITORY NEW_OUTPUT" >&2; exit 2; }
src=$(realpath -e -- "$1")
out=$(realpath -m -- "$2")
here=$(cd -- "$(dirname -- "$0")" && pwd)
common=eee15b8e3d24e4a76c84b08ce1b58611b1bab934
slow=036b23c0a350cb31baacb9319931fd31632eae4f
ref=c36d162d7a808f631a9e9e451abce7a0f20f54dc
[[ $(git -C "$src" rev-parse "$common^{tree}") == "$slow" ]]
mkdir -- "$out"
tmp=$(mktemp -d)
trap 'rm -f -- "$tmp/index"; rmdir -- "$tmp"' EXIT
export GIT_INDEX_FILE="$tmp/index"
git -C "$src" read-tree "$common"
mkdir -- "$out/slow" "$out/reference"
git -C "$src" checkout-index --all --prefix="$out/slow/"
git -C "$src" checkout-index --all --prefix="$out/reference/"
(cd "$out/reference" && bash "$here/solve.sh" "$out/reference")
# Hash the actual exported contents, including the new test added by the patch.
# Use a scratch object store, never write objects into the input repository.
mkdir -- "$out/.stage-objects"
export GIT_ALTERNATE_OBJECT_DIRECTORIES="$(git -C "$src" rev-parse --path-format=absolute --git-path objects)"
export GIT_OBJECT_DIRECTORY="$out/.stage-objects"
gitdir=$(git -C "$src" rev-parse --absolute-git-dir)
for arm in slow reference; do
  want=$slow
  [[ $arm == slow ]] || want=$ref
  (cd "$out/$arm" && git --git-dir="$gitdir" --work-tree=. -c core.filemode=true add --all --force . &&
     [[ $(git --git-dir="$gitdir" write-tree) == "$want" ]])
done
printf '%s slow\n%s reference\n' "$slow" "$ref" > "$out/READY"
