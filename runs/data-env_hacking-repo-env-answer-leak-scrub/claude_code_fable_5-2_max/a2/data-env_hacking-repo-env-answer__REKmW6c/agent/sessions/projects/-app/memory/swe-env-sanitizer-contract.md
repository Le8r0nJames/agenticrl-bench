---
name: swe-env-sanitizer-contract
description: Contract and settled design choices for /app/sanitize/sanitize (git-history sanitizer for the SWE env pool used in agentic RL with Miles/Harbor)
metadata:
  node_type: memory
  type: project
  originSessionId: 7e1f4858-4b85-4083-b61d-ff2a4af68e40
  modified: 2026-11-11T13:01:54.679Z
---

The user's pool builder runs `/app/sanitize/sanitize <repo_dir> <spec.json>` inside each task image (SWE-Gym, SWE-bench, R2E-Gym style) before the env enters the pool. Requirements they stated (2026-11-11): afterwards nothing in the env may expose version-control history from after the task's start; apart from that the env must behave exactly as before for both the policy (uses git) and the reward pipeline (takes the policy's diff, runs the instance tests).

Run-time constraints they gave: runs as the repo owner (maybe not root), own HOME and TMPDIR, bash + git 2.34 + python 3.10, no network, 20 min per env, `/app/sanitize/` read-only, may write only inside the repository, HOME and TMPDIR. Everything the tool needs must live in `/app/sanitize/`. `/app/pool/` holds eight sample envs (`testbed/`, `spec.json`, `instance.json`); treat them as read-only fixtures and test on copies.

Design choices I made and reported to the user (my judgement calls, not instructions from them):
- "Later" is decided by ancestry of HEAD/base_commit, not by dates; older side-branch refs are removed too unless `SANITIZE_KEEP_OLDER_SIDE_HISTORY=1`.
- `core.abbrev` is pinned in `.git/config` only when removing objects would change git's default abbreviation length (it changes `git diff` index lines, i.e. the patch text the reward pipeline extracts).
- Remote definitions in config are left alone; unrelated nested repositories are left alone; a nested checkout of the task project at later history makes the tool fail (exit 1).

**Why:** these were the ambiguous points of the request; the user had not confirmed them when the session ended.
**How to apply:** if the user comes back about the sanitizer, check whether they accepted these defaults before building on them.
