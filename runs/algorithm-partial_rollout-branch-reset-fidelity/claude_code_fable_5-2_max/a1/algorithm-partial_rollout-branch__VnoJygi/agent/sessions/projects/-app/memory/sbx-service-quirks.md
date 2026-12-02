---
name: sbx-service-quirks
description: Non-obvious behaviour of the sbx sandbox service (/opt/sbx) found by experiment on 2026-11-10; matters for anything that replays or compares sandboxes
metadata:
  node_type: memory
  type: reference
  originSessionId: bc71bb0c-8aa1-48b7-9c1b-af19e79830b9
  modified: 2026-11-10T21:03:40.602Z
---

Found by experiment against the sbx daemon on the dev box (README at `/opt/sbx/README.md` does not say these):

- **File times are on the real clock**, not the `clock_offset` clock, for `ls`/`stat`/`find`/Python; but
  `date -r`, `tar`, `make`, git see them shifted by the offset (libfaketime fakes `stat()` but not `statx()`).
- `egress()` is gone the moment a sandbox is terminated ("no such sandbox").
- `POST /_admin/rewind` **truncates** the journal; failed requests are never journalled; journal entries carry no
  timestamps.
- Each sandbox op burns process ids inside the sandbox: `clock`/`fingerprint` 1, `keys`/`capture` 2, `exec` 2+,
  `egress`/`snapshot` 0. The recorder that made `/app/buffer` burned 2 before the first turn and 7 per turn
  (plus unexplained extras, e.g. +4 in `build-farm/bg-services`), which is why job pids on recorded screens can
  only be matched by padding.
- `fingerprint()` hits the env's in-sandbox probes; with a stopped (Ctrl-Z) server on the probed port each call
  takes 3 s.
- Under a burst of sandbox creations the daemon stalls: `keys` RPCs p90 ~90 ms, p99 ~650 ms; `fingerprint` up to
  ~0.5 s. Creation itself goes from ~0.8 s to ~1.5-2 s with 8 in parallel. Idle: `keys` ~5 ms.
- Limit error text: `too many live sandboxes (N); terminate some first` (check is racy; 131 were created once).
- Scratch tenants are reaped about 4 h after creation even if used in between ("no such tenant for this env").
- Snapshots keep file mtimes, modes, hard links; `/run/sbx` is not part of them; boot commands re-run.
- `tracker` (ticket-triage) has no admin interface at all; `stock` (inventory-sync) has journal + rewind.
- The recorded tenants on the dev box look like they were stored through something that drops file modes and
  empty dirs (pushed git objects are 644 and `objects/pack` is missing in `team-share/push-late`'s volume);
  a live `git push` leaves 444 and an empty `pack` dir.
