---
name: package-mirror-serves-upstream-harbor
description: "The rollout box has no internet, but its PyPI mirror is reachable and serves every upstream harbor release (useful for reading old upstream source)"
metadata:
  node_type: memory
  type: reference
  originSessionId: 0ead6a4d-ea31-4cb6-92aa-558431550e9b
  modified: 2026-11-10T16:44:13.844Z
---

The terminal-RL rollout box is described as having no internet, but the package mirror it was built from is reachable:
`http://pypi-mirror.modal.local:5555/simple/<package>/` (JSON index; file URLs are relative to that path).

It serves every upstream `harbor` release (0.1.0 ... 0.25.x, wheels and sdists). On 2026-11-10 I used it to fetch the
upstream 0.20.0 wheel into `/tmp/ref` and diff it against the installed 0.23.0 (3e30cca0) in
`/opt/venvs/rollout-next`; that showed exactly which upstream changes sit under the old `harbor-miles-v0.20.0`
branch. The Miles branch itself is not on the mirror (it was a git install, since deleted).

Read-only use: unpack into a scratch dir and read; do not install into `/opt/venvs/rollout-next` (shared image).
Related: [[harbor-migration-notes]] (`/app/NOTES.md` holds the migration findings).
