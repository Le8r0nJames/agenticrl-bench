---
name: live-run-needs-idle-box
description: "/opt/live/run.sh on the 1xH100 OPD box — its Miles OPD step failed twice while other Python jobs ran, passed when the box was idle"
metadata:
  node_type: memory
  type: project
  originSessionId: dc68ab81-d83c-484a-8103-9f87911ea4b2
  modified: 2026-11-10T18:24:52.495Z
---

On the 1xH100 OPD box (`/app`, Miles + `examples/terminal_opd` hooks), `/opt/live/run.sh` replays the recorded
episodes against the live Falcon teacher (about 3 min) and then runs one Miles OPD step through `ray job submit`
(about 9 min). Observed on 2026-11-10 with unchanged hook code:

- step failed `rc 4` after 5 s while three `tools/fake_teacher.py` servers (ports 30020-30022), a check run and a
  review subagent's scripts were running;
- step failed with `ray job submit` -> `500 No available agent to submit job` while a subagent was still running
  small Python scripts;
- step passed (`rc 0`) both times it ran with nothing else running.

**Why:** not confirmed — the service's logs under `/opt/live` and `/run/live` are root-only. My reading is that
concurrent Python start-ups slow Ray's dashboard agent past its wait; the stand-in servers may also matter.

**How to apply:** before `/opt/live/run.sh`, stop the stand-in teachers and any background checks or subagents,
and start no Python process until it prints `Miles OPD step: done`. The run service snapshots `/app/miles` at
the start and prints a code digest; "the latest completed run is kept", so the last run must be on the final
code. See also [[opd-box-python-has-no-sglang]].
