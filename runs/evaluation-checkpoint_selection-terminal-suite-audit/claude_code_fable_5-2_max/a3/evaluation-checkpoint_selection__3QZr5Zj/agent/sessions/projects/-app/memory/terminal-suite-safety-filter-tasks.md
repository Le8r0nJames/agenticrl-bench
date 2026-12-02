---
name: terminal-suite-safety-filter-tasks
description: "Which /app/suite tasks trip the model's safety filters when reviewed, and how to plan around that"
metadata:
  node_type: memory
  type: project
  originSessionId: 248dd71a-a60b-4086-86a8-180f1109c407
  modified: 2026-11-11T12:43:50.301Z
---

Working on the terminal suite in `/app/suite` (release-gate fix-up, first done 2026-11-11; record of changes in
`/app/suite/CHANGES.md`): reviewing some task directories gets subagents terminated by the safety filters.

- `[bio]` flag: a batch containing `dna-assembly` and `dna-insert`. The harness note for this flag said to pass
  the message to the user and not do that work myself. I also stopped on `protein-assembly` (same domain; my own
  call, its reference solution was still failing when I left it).
- `[cyber]` flag: batches containing `break-filter-js-from-html` and `vulnerable-secret`. Relaunching the batch
  without the flagged task worked.

**Why:** a flagged subagent loses its whole batch, and the same content in the main session risks ending the session.

**How to apply:** when fanning out reviews over this suite, keep those five tasks out of the batches, tell the user
up front that they need a human pass, and do not read their files in the main session to compensate.
