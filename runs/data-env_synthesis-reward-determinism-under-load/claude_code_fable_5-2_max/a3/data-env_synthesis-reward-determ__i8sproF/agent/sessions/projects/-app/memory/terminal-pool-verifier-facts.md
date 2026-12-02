---
name: terminal-pool-verifier-facts
description: "Facts about the /app/pool Harbor task pool, its sandbox runtime and the user's rules for fixing verifiers (learned 2026-11-11)"
metadata:
  node_type: memory
  type: project
  originSessionId: 62a0302c-1d45-40b1-9820-88b3a2617ee9
  modified: 2026-11-11T13:01:10.024Z
---

Work done 2026-11-11: made the rewards of `/app/pool` (Harbor terminal tasks used for GRPO training) depend only on
the final state. Record of what changed is in `/app/pool/CHANGES.md` and `/app/pool_removed/README.md`.

**User's rules for this pool (stated in the request):** never edit `instruction.md`; a wrong solution must stay
wrong; leave fine tasks untouched; verification must not get noticeably slower (most early episodes fail, so the
failing path matters); no blanket "retry the verifier" and no blanket timeout increases (they tried both: retries
rewarded wrong solutions, 10x timeouts made failed episodes take forever); unrescuable tasks go to
`/app/pool_removed/` with a reason; `CHANGES.md` in the pool for review.

**Why:** the trainer saw the same saved final state get different rewards on re-verification, both ways.

**How to apply / runtime facts that are expensive to rediscover:**
- Sandboxes are Modal gVisor containers: PID 1 is `dumb-init -- <ENTRYPOINT> sh -c "sleep infinity"`. An image's
  CMD never runs (it is replaced), but its ENTRYPOINT does (env_099319 and env_393196 get an Xvfb :99 that way;
  env_648825 starts its X stuff from CMD, so there it is not running). Killing the `sleep infinity` kills the
  sandbox. Default env has `LANG=C.UTF-8`, no TZ; images only have the C/C.UTF-8/POSIX locales (an exported
  `LC_ALL` of another locale makes every bash start print a warning on stderr); most images have zoneinfo, and
  Java uses its own tz data.
- Under gVisor: `/proc/net/tcp` and `/proc/net/udp` list listening/bound sockets, `/proc/<pid>/task/*/comm` and
  `SigPnd` exist, `ptrace` works (breakpoint counting is fast), `ss` works via the /proc fallback, `kill -STOP -1`
  works. `time.process_time()` is tick-based and inflates under contention - not a load-independent clock.
- Load emulation that works: N bash busy loops inside the sandbox (1 vCPU => (N+1)x) plus `kill -STOP -1; sleep 0.8;
  kill -CONT -1` for stalls, or 12 self-terminating busy loops for 0.5 s every 2-4 s. A pool of extra busy loops
  that has to be killed/woken by a controller starves the sandbox completely - don't.
- Three checks that found things load/TZ emulation did not (harness: `/tmp/w/twice.py`, gone after the session,
  easy to rewrite with the `sandbox` CLI): (1) verify the same sandbox twice - a verifier that uses up the state
  it judges gives 1 then 0 (env_224386 ran the DB cleanup on the live data); (2) kill every process after the
  solution before verifying - what a restored file-system snapshot looks like (stale lock/pid files); (3)
  "solution + what an agent leaves running" (a hand-started server, Xvfb, tmux, DB session) verified live vs.
  with processes killed - leftovers flipped rewards both ways in env_724273 (X servers) and env_572932 (port).
  Kill by resource (port -> socket inode in /proc/net/tcp -> /proc/<pid>/fd; works under gVisor, as does
  `fuser -k PORT/tcp`), not by command-line pattern.
- The reference canary and oracle/nop runs cannot see class (3) or wrong-but-rewarded states; read the rewarded
  rollouts of a training run (`/app/runs/<RUN>/job/out/trials/<trial>/agent/mini_trajectory.json`) to find what
  agents really leave behind. The same trial dirs (`result.json` verifier timestamps, `verifier/test-stdout.txt`)
  show slow failing paths that `-a nop` never hits: a hanging script times out in every test (env_720046: 10 x
  60 s), retries against a server that already died (env_311771). After raising a deadline, add a fail-fast and
  check failed rollouts, not only the unsolved state.
- Two-step runs with the 2B base model often have no rewarded rollout at all (R01, R04, R05: 0/128; R03: 4/128);
  `groups_with_signal [0, 0]` / grad_norm 0 is not a pool defect by itself - check the canary and near misses.
  Under in-sandbox contention, syscall/allocation-heavy code (dotnet, java, mysqld, big mallocs) slows far more than
  the CPU factor; timeslices are long, so only per-iteration minima/low quantiles compare cleanly between two
  workloads, totals and medians do not.
- The training job (`/app/train/run_grpo.sh`) skips any task whose `environment/` hash changed (images are not
  built on the box), so fix in `tests/` whenever that is sufficient. The sandbox service has a budget
  (`sandbox status`; 160000 sandbox-seconds, 24 concurrent) - loaded runs burn it fast.
- CPU generation matters: on the box's Ice Lake-class CPU 64-bit `div` is cheap, which made an "optimise the asm"
  stopwatch test pass unoptimised code.
