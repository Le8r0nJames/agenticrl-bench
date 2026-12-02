---
name: pool-sandbox-runtime-facts
description: "Facts about the terminal-task pool's sandbox runtime (/app/pool) that are not written down in the repo and that verifier fixes depend on"
metadata:
  node_type: memory
  type: reference
  originSessionId: 9f17a9a8-2b2b-4807-b3af-60ce5465bcd4
  modified: 2026-11-10T18:25:04.693Z
---

Found while fixing reward nondeterminism in `/app/pool` (Nov 2026). Details of what changed per task are in `/app/pool/CHANGES.md`; this is only what one would otherwise have to rediscover.

- Sandboxes are Modal gVisor containers; PID 1 is `dumb-init -- sh -c sleep infinity`. The image's ENTRYPOINT/CMD is **not** run, so nothing a task says "is already running" (Xvfb, MySQL, a test window) is running unless the agent or the verifier starts it.
- Inside the sandbox: `ptrace` works, `ss -tlnp` works (prints a netlink warning, falls back to /proc), `fuser` works, `/proc/<pid>/task/*/comm` and `/proc/<pid>/io` exist, no `/proc/net/tcp`. Only C / C.UTF-8 / POSIX locales exist in the Ubuntu-based images; `tzdata` is present wherever python3 is installed, and Java/.NET/Node honour `TZ` regardless.
- CPU time reported inside gVisor is not load-independent, and the sandbox service places sandboxes on at least four CPU generations (cpu family/model 25/17 Zen 4, 26/2 Zen 5, 6/85 Skylake, 6/106 Ice Lake). Relative costs differ 1.5-2x between them (a `div` loop vs shifts, Python calls vs blits, memory copies), so a time ratio can put the same program on either side of a limit. Wall-clock limits were replaced by (a) `tests/loadclock.py` (spinner co-process; fine for pure CPU work, over-counts badly for syscall-heavy programs when other processes compete inside the sandbox), (b) pacing against a reference implementation doing the same work, and (c) exact counts where time cannot separate right from wrong (executed `div` instructions via ptrace, Python calls per frame via `sys.setprofile`).
- The on-box training job (`/app/train/run_grpo.sh`) does **not** reproduce host contention: its canary passed 66/66 on the unfixed pool. Starting many burner sandboxes does not create contention for another sandbox either. The only way found to emulate load is CPU hogs *inside* the sandbox, which is harsher than the cluster for syscall-heavy work.
- A task whose `environment/` changes is skipped by the on-box training job (`not_started`), so fixes were kept in `tests/` / `solution/`.

**How to apply:** when touching a verifier in this pool, wait on conditions instead of sleeping, never assume a process from the episode exists (or is gone), pin TZ/LANG for whatever the verifier runs, and leave the state as found.
