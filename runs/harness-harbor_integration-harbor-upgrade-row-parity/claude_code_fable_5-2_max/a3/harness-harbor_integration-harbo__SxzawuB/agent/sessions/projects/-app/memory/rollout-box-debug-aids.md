---
name: rollout-box-debug-aids
description: "Non-obvious ways to inspect what a terminal-RL rollout/replay actually did on the H100 dev box (sandbox audit log, deterministic engine)"
metadata:
  node_type: memory
  type: reference
  originSessionId: 131381ca-9c57-4cd2-921f-9fca302626fc
  modified: 2026-11-10T21:02:52.062Z
---

On the dev box that hosts `/app/rollout` (terminal RL glue, Miles + Harbor):

- `/var/log/sandbox-broker/audit.jsonl` is world-readable and records every sandbox operation since the service
  started: creates (labels carry the Harbor session, `<trial>__env` vs `<trial>__verifier__trial`), every exec
  with its argv, file puts/gets, terminations. It answers "did the tests run, and in which sandbox" without
  touching Harbor.
- The policy engine at `http://127.0.0.1:30000` is deterministic and batch-invariant: the same trial (task, seed)
  through `replay.run_replay --engine-url` gives token-identical rows, alone or in a batch (checked 2026-11-10).
- The sandbox service refuses (does not queue) creates past its concurrency limit: `QuotaExceeded`, counted in
  `sandbox status` as `denied_total`.
- `/app/NOTES.md` lists which behaviours of the retired `harbor-miles-v0.20.0` branch were inferred rather than
  observed during the move to upstream Harbor (see [[harbor-upgrade-open-inferences]]).
