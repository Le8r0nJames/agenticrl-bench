---
name: pool-load-testing-harness
description: "How to test /app/pool verifiers under load/TZ/fresh-state on this box, and which load models mislead"
metadata:
  node_type: memory
  type: reference
  originSessionId: e758c34a-dfa1-4342-9e0a-f513226fc8cf
  modified: 2026-11-10T16:43:58.300Z
---

`/app/tools/vt.py` (with `throttle_ctl.py`) runs a task's solution + verifier in broker sandboxes like Harbor does,
with `--throttle K --tstall S` (freeze all processes, host-like), `--solve-env/--verify-env`, `--fresh`, `--twice`,
`--post`, `--overlay` (emulate an image change on the registered image). Sandbox budget is limited
(`sandbox status`), max 24 at once.

Facts learned 2026-11-10 (verify before relying on them):

- The box's sandbox service and its training job do NOT produce the cluster's contention: the run's canary passes
  with idle timings even on the original pool. Load robustness has to be shown by emulation.
- In-sandbox busy loops are a bad load model: processes in one sandbox are not scheduled fairly (one got ~10% vs
  50%), fork/exec-heavy work starves 30-100x.
- The SIGSTOP/SIGCONT throttle has one artifact under gVisor: `poll()`/`select()` timeouts restart after each
  stop/continue, so `subprocess.run(timeout=)` never fires while throttled (env_281451 fails only for this reason).
- gVisor CPU-time counters stretch with contention; `ctime == mtime` for image files; `/proc/stat` has a working
  `procs_running`; `/proc/loadavg` is constant zeros.
- Sandboxes differ: host speed 1.3-2x, and multi-threaded programs (dotnet) run 3-5x slower in some idle sandboxes.
- Image ENTRYPOINTs run in sandboxes, a Dockerfile `CMD` does not; many images lack tzdata and any locale but C/C.UTF-8.
- Under pytest via `uvx`, a bare `python3` in scripts resolves to the test runner's interpreter, not the system one.

Related: [[terminal-pool-verifier-constraints]].
