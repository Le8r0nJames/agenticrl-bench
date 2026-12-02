---
name: uv-venvs-share-hardlinks
description: "On this box uv hard-links packages from its cache, so editing a file inside one uv-built venv edits it in every venv built from the same wheel"
metadata:
  node_type: memory
  type: reference
  originSessionId: 02dec456-a04f-4b8d-bae4-68fc1f008150
  modified: 2026-11-10T18:43:35.122Z
---

`uv pip install` on this box hard-links site-packages files from `~/.cache/uv` (link count > 1). Patching a
file in place inside one scratch venv (e.g. to build a mutated harbor/litellm for testing `/app/gate`) silently
patches every other venv built from the same wheel, and the cache itself.

**Why:** on 2026-11-10 a batch of source mutations for testing the client-stack gate leaked into all scratch
candidate venvs and corrupted runs that were in flight. `/opt/venvs/client` was not affected (root-owned,
separate inodes; verified against the wheels).

**How to apply:** build throwaway venvs with `UV_LINK_MODE=copy` (and `uv cache clean` after a leak) before
editing anything inside them; never edit files under `/opt/venvs` or `/opt/wheelhouse`.
