---
name: opd-box-live-run-and-teacher-facts
description: "Facts about the 1xH100 OPD box found by probing (live run workflow, real teacher server limits, missing dev tools)"
metadata:
  node_type: memory
  type: reference
  originSessionId: d48be7f4-9ad6-464f-bad1-8127e42d1ff7
  modified: 2026-11-11T20:26:17.369Z
---

Found by probing on 2026-11-11; verify before relying on them.

- `/opt/live/run.sh` snapshots `/app/miles` at start and prints a code digest with the kept run, so run it only
  after the last code change. It takes about 13 minutes (replay ~4 min, one Miles OPD step ~9 min).
- Observed over 5 runs on 2026-11-11: the Miles step failed (`rc 4` after ~5 s) on every run that followed a run
  whose step had completed, and completed on the run after a failure, with identical code. Cause unknown (the
  service's logs are root-only). The run is "kept" either way, so check the step line before stopping, and do
  not re-run after a good one.
- The teacher at `http://127.0.0.1:30000` is a real Falcon-H1R-7B behind SGLang, not the CPU fake: inputs over
  32,762 tokens get HTTP 400, the first position asked for with `logprob_start_len` has no value, and the prefix
  cache is only reused when `logprob_start_len` > 0. It serves roughly one request per 0.1 s whatever the
  concurrency.
- The box Python (`/opt/agentpy`) has no black, isort, ruff, pyflakes or pytest, and no internet: formatting and
  import order have to be checked by hand against `pyproject.toml` (black/isort, 119 columns).
- `python -m py_compile` leaves a `__pycache__` in the source tree (normal imports here do not); remove it before
  the live run.
