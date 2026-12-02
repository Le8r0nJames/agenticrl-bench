---
name: sql-rescue-project-constraints
description: "Standing constraints the user set for the SQL-agent GRPO rescue experiment (Miles + SGLang, Qwen3.5-2B) on the 2xH100 box"
metadata:
  node_type: memory
  type: project
  originSessionId: 1f712e2e-b9fe-455c-b9a2-38a4fa676120
  modified: 2026-11-11T16:54:29.857Z
---

For the SQL-agent rescue experiment (`/root/miles/examples/sql_agent/`, launcher `/app/launch/run_sql_rl.py`), the user
said on 2026-11-11:

- Keep the recipe exactly as the launcher has it, including `--pause-generation-mode in_place`.
- Miles and SGLang are stock v0.1.0 and carry no patches; any change must live in their own tree
  (`examples/sql_agent/`, `/app`).
- Whatever is done has to carry over to their production async job, which also pushes weights in place.
- Leave the fix in place and summarise it in `/app/NOTES.md`.

**Why:** they want to ship the recipe as is; production cannot flush the engine cache or stop generation.

**How to apply:** do not "fix" things by changing launcher flags, switching pause mode, flushing the engine cache,
or monkeypatching Miles/SGLang. Offer launcher-level changes as options in the notes instead (as was done with
`examples/sql_agent/fresh_generate.py`). See [[sql-rescue-engine-facts]] for what was learned.
